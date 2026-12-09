/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

// Scratch-disk caching of particle stacks.
//
// The cache mirrors the source tree:
//
//   <scratch_dir>/relion_volatile/<project>/<relative source path>
//   <scratch_dir>/relion_volatile/<project>/_absolute/<absolute source path>
//
// A whole stack is copied verbatim with copy_file_range() (16 MB read/write
// fallback), keeping the bytes, the slice numbering and the source mtime. A
// cached stack is a hit when its size and nanosecond mtime are exactly those
// of the source; anything else is copied again. The reader selects slices with
// the usual "<imgno>@<stack>" mechanism, so a job that uses several slices of
// one stack opens that stack once. Source paths containing ".." are not
// mirrored: normalising them lexically is wrong in the presence of symlinks,
// so those stacks are read from their source instead.
//
// Concurrent jobs share one cache:
//
// - every process holds an flock lease while it runs; LRU eviction never
//   removes a stack used after the oldest live lease started
// - one job copies a given stack; the others see its ".tmp" claim, skip that
//   copy and re-check the published file after the copy phase
// - space is checked first; the least recently used stacks (by atime) are
//   removed only when free - keep_free is too small for the new ones
//
// Usage is tracked with atime because the cached mtime is the source mtime,
// which is the hit key. Each operation below documents its syscall cost.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

#include "src/exp_model.h"

using namespace gravis;

namespace
{
	const long int NS_PER_SEC = 1000000000L;

	// FNV-1a, only used to make sanitized project names unique.
	uint64_t fnv1a(const std::string &s)
	{
		uint64_t h = 0xcbf29ce484222325ull;
		for (unsigned char c : s)
		{
			h ^= c;
			h *= 0x100000001b3ull;
		}
		return h;
	}

	struct FileStamp
	{
		bool ok = false;
		long int size = 0;
		long int mtime_ns = 0;
		long int atime_ns = 0;
	};

	FileStamp stampOf(const struct stat &st)
	{
		FileStamp s;
		s.ok = true;
		s.size = (long int) st.st_size;
#if defined(__APPLE__)
		s.mtime_ns = (long int) st.st_mtimespec.tv_sec * NS_PER_SEC + st.st_mtimespec.tv_nsec;
		s.atime_ns = (long int) st.st_atimespec.tv_sec * NS_PER_SEC + st.st_atimespec.tv_nsec;
#else
		s.mtime_ns = (long int) st.st_mtim.tv_sec * NS_PER_SEC + st.st_mtim.tv_nsec;
		s.atime_ns = (long int) st.st_atim.tv_sec * NS_PER_SEC + st.st_atim.tv_nsec;
#endif
		return s;
	}

	FileStamp statFile(const FileName &fn)
	{
		struct stat st;
		if (stat(fn.c_str(), &st) != 0)
			return FileStamp();
		return stampOf(st);
	}

	// A cached stack is valid only when its size and mtime are exactly those
	// of the source; anything else is re-cached.
	bool matchesSource(const FileStamp &st, long int size, long int mtime_ns)
	{
		return st.ok && st.size == size && st.mtime_ns == mtime_ns;
	}

	long int nowNs()
	{
		struct timespec ts;
		clock_gettime(CLOCK_REALTIME, &ts);
		return (long int) ts.tv_sec * NS_PER_SEC + ts.tv_nsec;
	}

	// The cached file keeps the source mtime (that is the quick check), so
	// "recently used" is tracked with the atime. Explicitly setting it works
	// even when the file system is mounted with noatime/relatime.
	bool touchAtime(const FileName &fn)
	{
		struct timespec ts[2];
		ts[0].tv_sec = 0;
		ts[0].tv_nsec = UTIME_NOW;
		ts[1].tv_sec = 0;
		ts[1].tv_nsec = UTIME_OMIT;
		return utimensat(AT_FDCWD, fn.c_str(), ts, 0) == 0;
	}

	bool isDir(const FileName &fn)
	{
		struct stat st;
		return stat(fn.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
	}

	bool makeDir(const FileName &fn, mode_t mode)
	{
		// Honour the user's umask: the cache is data the job reads back, so it
		// must not become more permissive than the files the job creates.
		if (mkdir(fn.c_str(), mode) == 0)
			return true;
		return errno == EEXIST && isDir(fn);
	}

	bool makeDirPath(const FileName &fn, mode_t mode)
	{
		for (size_t pos = 1; pos < fn.length(); pos++)
		{
			if (fn[pos] != '/')
				continue;
			const FileName prefix = fn.substr(0, pos);
			if (!isDir(prefix) && !makeDir(prefix, mode))
				return false;
		}
		return isDir(fn) || makeDir(fn, mode);
	}

	void readDir(const FileName &fn, std::vector<std::string> &names)
	{
		names.clear();
		DIR *dir = opendir(fn.c_str());
		if (!dir)
			return;

		struct dirent *entry;
		while ((entry = readdir(dir)) != NULL)
		{
			const std::string name = entry->d_name;
			if (name != "." && name != "..")
				names.push_back(name);
		}
		closedir(dir);
	}

	long int freeSpaceBytes(const FileName &fn)
	{
		struct statvfs vfs;
		if (statvfs(fn.c_str(), &vfs) != 0)
			return 0;
		return (long int) vfs.f_bsize * (long int) vfs.f_bavail;
	}

	std::string hostName()
	{
		char nodename[64] = "undefined";
		gethostname(nodename, sizeof(nodename));
		nodename[sizeof(nodename) - 1] = '\0'; // gethostname need not terminate
		return std::string(nodename);
	}

	// flock() reports EINTR when a signal arrives while it waits.
	bool flockNoBlock(int fd)
	{
		int rc;
		do
		{
			rc = flock(fd, LOCK_EX | LOCK_NB);
		}
		while (rc != 0 && errno == EINTR);
		return rc == 0;
	}

	// ------------------------------------------------------------------
	// Mirrored paths
	// ------------------------------------------------------------------

	FileName cacheRoot(const FileName &fn_scratch)
	{
		FileName fn = fn_scratch;
		if (fn.length() > 0 && fn[fn.length() - 1] != '/')
			fn += '/';
		return fn + "relion_volatile/";
	}

	FileName leasesDir(const FileName &fn_root)
	{
		return fn_root + "leases/";
	}

	// Turn a STAR path into its mirrored cache path under fn_project. Returns
	// an empty name when the path cannot be mirrored exactly: "..", a
	// non-CLEAN path, a reserved component, or an extension the RELION reader
	// would misinterpret.
	FileName mirrorPath(const FileName &fn_project, const FileName &fn_source, bool is_3D)
	{
		const FileName source = fn_source.removeFileFormat();

		const std::string ext = source.getExtension();
		const bool ext_ok = is_3D ? (ext == "mrc" || ext == "map") : (ext == "mrcs");
		if (!ext_ok)
			return "";

		const bool absolute = (!source.empty() && source[0] == '/');
		const size_t start = absolute ? 1 : 0;

		std::vector<std::string> parts;
		size_t pos = start;
		while (pos <= source.length())
		{
			const size_t slash = source.find('/', pos);
			const std::string comp = (slash == std::string::npos)
			                       ? source.substr(pos) : source.substr(pos, slash - pos);
			pos = (slash == std::string::npos) ? source.length() + 1 : slash + 1;

			if (comp.empty() || comp == ".")
				continue;
			// ".." cannot be normalised without resolving symlinks.
			if (comp == "..")
				return "";

			parts.push_back(comp);
		}

		if (parts.empty() || parts.back().length() > 200)
			return "";

		// "_absolute" is how absolute paths are marked; a relative path that
		// starts with it would collide with them.
		if (!absolute && parts[0] == "_absolute")
			return "";

		FileName rel;
		if (absolute)
			rel += "_absolute/";
		for (size_t i = 0; i + 1 < parts.size(); i++)
		{
			rel += parts[i];
			rel += '/';
		}
		rel += parts.back();

		return fn_project + rel;
	}

	// ------------------------------------------------------------------
	// Per-stack claims
	// ------------------------------------------------------------------

	// Claim on one stack. A job that loses the claim skips the copy and
	// re-checks the destination after the copy phase. A live copy keeps
	// updating the claim's mtime; an older claim belongs to a job that died.
	const long int CLAIM_STALE_NS = 600L * NS_PER_SEC;

	FileName claimPath(const FileName &fn_dest)
	{
		return fn_dest + ".tmp";
	}

	// Returns a writable fd owning the claim, -1 when another live job owns
	// it, or -2 on an unexpected error (errno set).
	int claimEntry(const FileName &fn_tmp)
	{
		for (int attempt = 0; attempt < 2; attempt++)
		{
			const int fd = open(fn_tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
			if (fd >= 0)
				return fd;
			if (errno != EEXIST)
				return -2;

			const FileStamp st = statFile(fn_tmp);
			if (!st.ok)
				continue; // vanished; try again

			if (nowNs() - st.mtime_ns > CLAIM_STALE_NS)
			{
				unlink(fn_tmp.c_str());
				continue;
			}
			return -1;
		}
		return -1;
	}

	// ------------------------------------------------------------------
	// Raw whole-stack copy
	// ------------------------------------------------------------------

	// copy_file_range() avoids a user-space bounce buffer. It is only used
	// when the C library provides it; the stream copy is the fallback.
#if defined(__linux__) && defined(__GLIBC__) && ((__GLIBC__ > 2) || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 27))
#define RELION_HAVE_COPY_FILE_RANGE 1
#else
#define RELION_HAVE_COPY_FILE_RANGE 0
#endif

	bool copyFileRangeAll(int fd_in, int fd_out, size_t nbytes, size_t &bytes_done)
	{
		bytes_done = 0;
#if RELION_HAVE_COPY_FILE_RANGE
		off64_t in_off = 0;
		off64_t out_off = 0;
		while (bytes_done < nbytes)
		{
			const ssize_t n = copy_file_range(fd_in, &in_off, fd_out, &out_off,
			                                  nbytes - bytes_done, 0);
			if (n > 0)
			{
				bytes_done += (size_t) n;
				continue;
			}
			if (n == 0 || errno != EINTR)
				return false;
		}
		return true;
#else
		(void) fd_in;
		(void) fd_out;
		(void) nbytes;
		return false;
#endif
	}

	bool copyBytes(FILE *fin, FILE *fout, size_t nbytes, std::vector<char> &chunk)
	{
		// Fewer read/write syscalls on the source (HDD/NFS) and destination.
		const size_t chunk_size = 16u << 20;
		while (nbytes > 0)
		{
			const size_t n = std::min(nbytes, chunk_size);
			if (chunk.size() < n)
				chunk.resize(n);
			if (fread(chunk.data(), 1, n, fin) != n)
				return false;
			if (fwrite(chunk.data(), 1, n, fout) != n)
				return false;
			nbytes -= n;
		}
		return true;
	}

	// Copy one whole stack into the already-claimed temporary file fn_tmp (fd)
	// and publish it over fn_dest. The source mtime is preserved; the atime is
	// "now" and is the LRU clock.
	bool copyWholeStack(const FileName &fn_src, const FileName &fn_tmp, int fd,
	                    const FileName &fn_dest, size_t size, long int mtime_ns,
	                    std::vector<char> &buf)
	{
		int fd_in = -1;
#ifdef O_NOATIME
		// Avoid an atime update on the source (a metadata write on NFS/HDD).
		fd_in = open(fn_src.c_str(), O_RDONLY | O_CLOEXEC | O_NOATIME);
		if (fd_in < 0 && (errno == EPERM || errno == EACCES))
#endif
			fd_in = open(fn_src.c_str(), O_RDONLY | O_CLOEXEC);
		if (fd_in < 0)
		{
			close(fd);
			unlink(fn_tmp.c_str());
			return false;
		}

		FILE *fin = fdopen(fd_in, "rb");
		if (!fin)
		{
			close(fd_in);
			close(fd);
			unlink(fn_tmp.c_str());
			return false;
		}
#ifdef POSIX_FADV_SEQUENTIAL
		posix_fadvise(fileno(fin), 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

		FILE *fout = fdopen(fd, "wb");
		if (!fout)
		{
			close(fd);
			unlink(fn_tmp.c_str());
			fclose(fin);
			return false;
		}

		bool ok = true;
		size_t done = 0;
		if (!copyFileRangeAll(fileno(fin), fileno(fout), size, done))
		{
			// copy_file_range() used explicit offsets, so the stdio positions
			// are still at the start of both files.
			if (fseeko(fout, (off_t) done, SEEK_SET) != 0
			    || fseeko(fin, (off_t) done, SEEK_SET) != 0
			    || !copyBytes(fin, fout, size - done, buf))
				ok = false;
		}

		if (fclose(fout) != 0)
			ok = false;

		// The copy must be byte-identical to the source snapshot the hit test
		// used. If the source changed while we were reading it, discard the
		// copy instead of publishing it under an old mtime.
		if (ok)
		{
			struct stat st;
			if (fstat(fileno(fin), &st) != 0
			    || (long int) st.st_size != (long int) size
			    || stampOf(st).mtime_ns != mtime_ns)
				ok = false;
		}
		fclose(fin);

		if (ok)
		{
			struct timespec ts[2];
			ts[0].tv_sec = 0;
			ts[0].tv_nsec = UTIME_NOW;
			ts[1].tv_sec = (time_t) (mtime_ns / NS_PER_SEC);
			ts[1].tv_nsec = (long) (mtime_ns % NS_PER_SEC);
			if (utimensat(AT_FDCWD, fn_tmp.c_str(), ts, 0) != 0)
				ok = false;
		}

		if (ok && rename(fn_tmp.c_str(), fn_dest.c_str()) != 0)
			ok = false;

		if (!ok)
			unlink(fn_tmp.c_str());

		return ok;
	}

	// ------------------------------------------------------------------
	// Least-recently-used cleanup
	// ------------------------------------------------------------------

	struct CacheItem
	{
		FileName fn;
		long int atime_ns = 0;
		long int size = 0;
	};

	void walkCacheDir(const FileName &fn_dir, long int now_ns, std::vector<CacheItem> &items)
	{
		std::vector<std::string> names;
		readDir(fn_dir, names);

		for (const std::string &name : names)
		{
			const FileName fn = fn_dir + name;
			struct stat st;
			if (lstat(fn.c_str(), &st) != 0)
				continue;

			if (S_ISDIR(st.st_mode))
			{
				walkCacheDir(fn + "/", now_ns, items);
				continue;
			}
			if (!S_ISREG(st.st_mode))
				continue;
			if (name == "CACHE_INFO")
				continue;

			const FileStamp stamp = stampOf(st);

			// Hidden files belong to the file system (.nfs*), not to the cache.
			if (!name.empty() && name[0] == '.')
				continue;
			if (name.length() >= 4 && name.compare(name.length() - 4, 4, ".tmp") == 0)
			{
				// A claim from a job that died.
				if (now_ns - stamp.mtime_ns > 3600L * NS_PER_SEC)
					unlink(fn.c_str());
				continue;
			}

			CacheItem item;
			item.fn = fn;
			item.atime_ns = stamp.atime_ns;
			item.size = stamp.size;
			items.push_back(item);
		}
	}

	// Removes the least recently used stacks until keep_bytes + needed_bytes
	// are free. Stacks newer than the oldest live job lease are never touched.
	long int cleanupCache(const FileName &fn_root, long int keep_bytes, long int needed_bytes,
	                      long int protected_ns, long int now_ns, long int &n_removed)
	{
		std::vector<CacheItem> items;

		std::vector<std::string> projects;
		readDir(fn_root, projects);
		for (const std::string &project : projects)
		{
			if (project == "leases")
				continue;
			const FileName fn_project = fn_root + project + "/";
			if (isDir(fn_project))
				walkCacheDir(fn_project, now_ns, items);
		}

		std::sort(items.begin(), items.end(),
		          [](const CacheItem &a, const CacheItem &b)
		          {
			          if (a.atime_ns != b.atime_ns)
				          return a.atime_ns < b.atime_ns;
			          return a.fn < b.fn;
		          });

		const long int target = keep_bytes + needed_bytes;
		long int free_bytes = freeSpaceBytes(fn_root);

		for (const CacheItem &item : items)
		{
			if (free_bytes >= target)
				break;
			// The snapshot was taken before sorting; another job may have used
			// this stack in the meantime. Re-stat so a fresh atime protects it.
			const FileStamp st = statFile(item.fn);
			if (!st.ok)
			{
				free_bytes += item.size; // already gone
				continue;
			}
			if (st.atime_ns >= protected_ns)
				continue;
			if (unlink(item.fn.c_str()) == 0)
			{
				free_bytes += (long int) st.size;
				n_removed++;
			}
		}

		return freeSpaceBytes(fn_root);
	}

	// Start time of the oldest job still running on this node, or -1 when
	// there is none. Leases whose owner died are removed on the way.
	long int oldestLiveLease(const FileName &fn_root)
	{
		long int oldest = -1;
		std::vector<std::string> names;
		readDir(leasesDir(fn_root), names);

		for (const std::string &name : names)
		{
			const FileName fn = leasesDir(fn_root) + name;
			const int fd = open(fn.c_str(), O_RDONLY | O_CLOEXEC);
			if (fd < 0)
				continue;

			if (flockNoBlock(fd))
			{
				// Nobody holds it: the job that created it is gone.
				unlink(fn.c_str());
				close(fd);
				continue;
			}

			// "<host>.<pid>.<counter>.<start seconds>"; the start time is
			// always the field after the last dot.
			const size_t last_dot = name.rfind('.');
			if (last_dot != std::string::npos)
			{
				const long int start = (long int) atol(name.substr(last_dot + 1).c_str());
				if (start > 0 && (oldest < 0 || start < oldest))
					oldest = start;
			}
			close(fd);
		}

		return oldest;
	}
}

bool Experiment::getImageNameOnScratch(long int part_id, FileName &fn_img, bool is_ctf_image)
{
	if (fn_scratch == "")
		return false;

	if (is_ctf_image)
	{
		// 3D CTF volumes have their own per-particle mapping.
		if (part_id < 0 || part_id >= (long int) scratch_ctf_entry_of_particle.size()
		    || part_id >= (long int) scratch_ctf_imgno_of_particle.size())
			return false;
		const int32_t entry = scratch_ctf_entry_of_particle[part_id];
		if (entry < 0 || entry >= (long int) scratch_entry_paths.size())
			return false;
		const FileName &path = scratch_entry_paths[entry];
		if (path == "")
			return false;

		const int32_t imgno = scratch_ctf_imgno_of_particle[part_id];
		if (imgno > 0)
			fn_img = integerToString((int) imgno) + "@" + path;
		else
			fn_img = path;
		return true;
	}

	if (part_id < 0 || part_id >= (long int) scratch_entry_of_particle.size())
		return false;

	const int32_t entry = scratch_entry_of_particle[part_id];
	if (entry < 0 || entry >= (long int) scratch_entry_paths.size())
		return false;

	const FileName &path = scratch_entry_paths[entry];
	if (path == "")
		return false;

	if (part_id >= (long int) scratch_imgno_of_particle.size())
		return false;

	const int32_t imgno = scratch_imgno_of_particle[part_id];

	// The cached stack is a verbatim copy, so the slice number still selects
	// the same image. Whole-file particles (3D / tilt series) carry imgno 0.
	if (imgno > 0)
		fn_img = integerToString((int) imgno) + "@" + path;
	else
		fn_img = path;

	return true;
}

void Experiment::setScratchDirectory(FileName _fn_scratch, FileName _project, int verb)
{
	// Deriving the paths again must not leave a previous lease or mapping behind.
	closeScratchCache();
	fn_scratch = "";
	fn_scratch_root = "";
	scratch_entry_of_particle.clear();
	scratch_imgno_of_particle.clear();
	scratch_entry_paths.clear();
	scratch_ctf_entry_of_particle.clear();
	scratch_ctf_imgno_of_particle.clear();
	nr_on_scratch = 0;

	if (_fn_scratch == "")
		return;

	fn_scratch_root = cacheRoot(_fn_scratch);

	FileName project = _project;
	if (project == "")
	{
		// Two projects with the same directory name must not share a cache;
		// the hash of the full path makes the default namespace unique.
		char cwd[PATH_MAX];
		if (getcwd(cwd, sizeof(cwd)) == NULL)
			REPORT_ERROR("ERROR: cannot determine the current working directory");
		project = FileName(cwd).removeDirectories(0);

		char suffix[24];
		snprintf(suffix, sizeof(suffix), "_%08llx",
		         (unsigned long long) (fnv1a(std::string(cwd)) & 0xffffffffull));
		project += suffix;
	}

	std::string clean;
	bool changed = false;
	for (size_t i = 0; i < project.length(); i++)
	{
		const char c = project[i];
		const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
		               || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
		clean += safe ? c : '_';
		changed = changed || !safe;
	}
	if (changed)
	{
		char suffix[24];
		snprintf(suffix, sizeof(suffix), "_%08llx",
		         (unsigned long long) (fnv1a(project) & 0xffffffffull));
		clean += suffix;
	}
	if (clean == "" || clean == "." || clean == "..")
		clean = "project";

	fn_scratch = fn_scratch_root + clean + "/";

	if (verb > 0)
		std::cout << " + Scratch cache: " << fn_scratch << std::endl;
}

void Experiment::openScratchCache()
{
	if (fn_scratch == "" || scratch_lease_fd >= 0)
		return;

	if (!makeDirPath(leasesDir(fn_scratch_root), 0777) || !makeDirPath(fn_scratch, 0777))
		REPORT_ERROR("ERROR: cannot create the scratch directory " + fn_scratch);

	// The lease is held for the whole job, so another job's LRU cleanup never
	// removes a stack this job may read.
	static std::atomic<long int> lease_counter(0);
	const long int start = (long int) time(NULL);
	FileName fn_lease;
	int fd = -1;
	for (int attempt = 0; ; attempt++)
	{
		if (attempt > 8)
			REPORT_ERROR("ERROR: cannot keep a lease in " + leasesDir(fn_scratch_root));

		// A new name on every attempt: a sweeper may have taken the file
		// between its creation and our flock().
		fn_lease = leasesDir(fn_scratch_root) + hostName() + "."
		         + integerToString((int) getpid()) + "."
		         + integerToString(lease_counter.fetch_add(1)) + "."
		         + integerToString(start);

		fd = open(fn_lease.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0666);
		if (fd < 0)
			REPORT_ERROR("ERROR: cannot create the scratch lease " + fn_lease);
		if (!flockNoBlock(fd))
		{
			close(fd);
			continue;
		}

		// The sweeper may have removed the file after it appeared but before we
		// locked it; such a lease would protect nothing.
		struct stat st;
		if (fstat(fd, &st) == 0 && st.st_nlink > 0)
			break;
		close(fd);
	}

	scratch_lease_fd = fd;
	fn_scratch_lease = fn_lease;
	scratch_start_ns = start * NS_PER_SEC;
}

void Experiment::closeScratchCache()
{
	if (scratch_lease_fd >= 0)
	{
		unlink(fn_scratch_lease.c_str());
		close(scratch_lease_fd);
		scratch_lease_fd = -1;
		fn_scratch_lease = "";
		scratch_start_ns = 0;
	}
}

void Experiment::copyParticlesToScratch(int verb, RFLOAT keep_free_Gb, bool do_ctf_image)
{
	const long int n_part = (long int) particles.size();
	const bool whole_file = (is_3D || is_tomo);

	scratch_entry_of_particle.assign(n_part, -1);
	scratch_imgno_of_particle.assign(n_part, 0);
	scratch_entry_paths.clear();
	scratch_ctf_entry_of_particle.assign(n_part, -1);
	scratch_ctf_imgno_of_particle.assign(n_part, 0);
	nr_on_scratch = 0;

	if (fn_scratch == "")
		return;

	openScratchCache();
	if (scratch_lease_fd < 0)
		return;

	// One record per distinct source stack, plus the per-particle mapping.
	struct SourceStack
	{
		FileName clean;     // path without @imgno, with a :format specifier removed
		FileName mirror;    // cache path, empty when this stack is not cached
		long int size = 0;
		long int mtime_ns = 0;
		bool stat_ok = false;
	};

	std::vector<SourceStack> stacks;
	std::vector<int32_t> source_of_particle(n_part, -1);
	std::unordered_map<std::string, int32_t> index_of;

	for (long int p = 0; p < n_part; p++)
	{
		FileName fn_stack = particles[p].name;
		long int imgno = 0;
		fn_stack.decompose(imgno, fn_stack);
		if (whole_file)
			imgno = 0;
		else if (imgno < 1)
			imgno = 1;

		// The cleaned path is the cache identity: "stack.mrcs" and
		// "stack.mrcs:mrcs" are the same file and share one entry.
		const FileName clean = fn_stack.removeFileFormat();
		const auto ins = index_of.emplace(clean, (int32_t) stacks.size());
		if (ins.second)
		{
			SourceStack s;
			s.clean = clean;
			s.mirror = mirrorPath(fn_scratch, clean, is_3D);
			stacks.push_back(s);
		}

		source_of_particle[p] = ins.first->second;
		scratch_imgno_of_particle[p] = (int32_t) imgno;
	}

	// For 3D CTF correction every particle also has an rlnCtfImage volume.
	// Cache it like the particle data, with its own per-particle mapping.
	// Jobs that do not use CTF correction skip it, so they never touch those
	// files on the source.
	if (is_3D && do_ctf_image)
	{
		std::unordered_map<std::string, int32_t> ctf_index;
		for (long int p = 0; p < n_part; p++)
		{
			FileName fn_ctf;
			if (!MDimg.getValue(EMDL_CTF_IMAGE, fn_ctf, p) || fn_ctf == "")
				REPORT_ERROR("ERROR: missing rlnCtfImage for particle "
				             + integerToString(p) + " while filling the scratch cache");

			FileName ctf_stack = fn_ctf;
			long int ctf_imgno = 0;
			ctf_stack.decompose(ctf_imgno, ctf_stack);
			const FileName clean = ctf_stack.removeFileFormat();
			const auto ins = ctf_index.emplace(clean, (int32_t) stacks.size());
			if (ins.second)
			{
				SourceStack s;
				s.clean = clean;
				s.mirror = mirrorPath(fn_scratch, clean, true);
				stacks.push_back(s);
			}
			scratch_ctf_entry_of_particle[p] = ins.first->second;
			scratch_ctf_imgno_of_particle[p] = (ctf_imgno > 0) ? (int32_t) ctf_imgno : 0;
		}
	}

	const long int n_stacks = (long int) stacks.size();
	std::vector<char> present(n_stacks, 0);

	// The expensive part on NFS/HDD is metadata: one stat for the source and
	// one for the cached copy per stack. Do them concurrently so the round
	// trips overlap instead of being serialised.
	#pragma omp parallel for schedule(dynamic, 8)
	for (long int i = 0; i < n_stacks; i++)
	{
		SourceStack &s = stacks[i];
		if (s.mirror == "")
			continue;

		const FileStamp src = statFile(s.clean);
		if (!src.ok)
			continue;

		s.stat_ok = true;
		s.size = src.size;
		s.mtime_ns = src.mtime_ns;

		const FileStamp dst = statFile(s.mirror);
		if (matchesSource(dst, s.size, s.mtime_ns))
		{
			// Another job's LRU may remove the file between the stat and our
			// touch; re-check before trusting it.
			if (!touchAtime(s.mirror))
			{
				const FileStamp again = statFile(s.mirror);
				if (!matchesSource(again, s.size, s.mtime_ns))
					continue;
			}
			present[i] = 1;
		}
	}

	long int needed_bytes = 0;
	std::vector<long int> to_sync;
	for (long int i = 0; i < n_stacks; i++)
	{
		if (!stacks[i].stat_ok || present[i])
			continue;
		needed_bytes += stacks[i].size;
		to_sync.push_back(i);
	}

	const long int keep_bytes = (long int) (keep_free_Gb * 1024.0 * 1024 * 1024);
	const long int now_ns = nowNs();

	// The cache walk costs one stat per cached stack, so only do it when the
	// new stacks may not fit.
	const bool space_short = (freeSpaceBytes(fn_scratch_root) - keep_bytes < needed_bytes);

	long int n_removed = 0;
	long int free_bytes;
	if (space_short)
	{
		const long int oldest = oldestLiveLease(fn_scratch_root);
		long int protected_ns = (oldest > 0) ? oldest * NS_PER_SEC : scratch_start_ns;
		if (protected_ns <= 0)
			protected_ns = now_ns;
		free_bytes = cleanupCache(fn_scratch_root, keep_bytes, needed_bytes,
		                          protected_ns, now_ns, n_removed);
	}
	else
	{
		free_bytes = freeSpaceBytes(fn_scratch_root);
	}

	// If the disk still cannot take everything, sync only what fits; the rest
	// is read from the original location.
	long int available = free_bytes - keep_bytes;
	if (available < 0)
		available = 0;

	std::vector<int> sync;
	long int n_skipped = 0;
	for (long int i : to_sync)
	{
		SourceStack &s = stacks[i];
		if (s.size < 0 || (long int) s.size > available)
		{
			n_skipped++;
			continue;
		}
		available -= s.size;
		sync.push_back((int) i);
	}

	if (!sync.empty())
	{
		// Create the mirrored directories first.
		std::set<std::string> made;
		for (const int i : sync)
		{
			const FileName &fn = stacks[i].mirror;
			const size_t slash = fn.rfind('/');
			const std::string dir = (slash == std::string::npos) ? "" : fn.substr(0, slash);
			if (dir != "" && made.insert(dir).second && !isDir(dir))
				makeDirPath(dir, 0777);
		}
	}

	std::vector<char> copied(n_stacks, 0);
	std::vector<char> busy(n_stacks, 0);
	std::atomic<long int> n_synced_atomic(0);
	std::atomic<long int> bytes_synced_atomic(0);

	#pragma omp parallel
	{
		std::vector<char> buf;

		#pragma omp for schedule(dynamic, 1)
		for (long int k = 0; k < (long int) sync.size(); k++)
		{
			const int i = sync[k];
			const SourceStack &s = stacks[i];

			// Another job may have published this stack between the hit test
			// and now; re-use it instead of copying the same bytes again.
			const FileStamp published = statFile(s.mirror);
			if (matchesSource(published, s.size, s.mtime_ns))
			{
				bool usable = touchAtime(s.mirror);
				if (!usable)
				{
					const FileStamp again = statFile(s.mirror);
					usable = matchesSource(again, s.size, s.mtime_ns);
				}
				if (usable)
				{
					present[i] = 1;
					continue;
				}
			}

			const FileName fn_tmp = claimPath(s.mirror);
			const int fd = claimEntry(fn_tmp);
			if (fd == -1)
			{
				// Another job is copying this stack; try to re-use it after
				// the copy phase instead of duplicating the I/O.
				busy[i] = 1;
				continue;
			}
			if (fd == -2)
				continue;

			if (copyWholeStack(s.clean, fn_tmp, fd, s.mirror,
			                   (size_t) s.size, s.mtime_ns, buf))
			{
				copied[i] = 1;
				n_synced_atomic.fetch_add(1);
				bytes_synced_atomic.fetch_add(s.size);
			}
		}
	}

	// A stack that another job was copying may have been published by now.
	for (const int i : sync)
	{
		if (!busy[i] || present[i])
			continue;
		const FileStamp st = statFile(stacks[i].mirror);
		if (matchesSource(st, stacks[i].size, stacks[i].mtime_ns))
		{
			if (!touchAtime(stacks[i].mirror))
			{
				const FileStamp again = statFile(stacks[i].mirror);
				if (!matchesSource(again, stacks[i].size, stacks[i].mtime_ns))
					continue;
			}
			present[i] = 1;
		}
	}

	for (const int i : sync)
	{
		if (!copied[i])
		{
			if (!present[i])
				n_skipped++;
			continue;
		}
		present[i] = 1;
	}

	const long int n_synced = n_synced_atomic.load();
	const long int bytes_synced = bytes_synced_atomic.load();

	scratch_entry_paths.assign(n_stacks, "");
	for (long int i = 0; i < n_stacks; i++)
		if (present[i])
			scratch_entry_paths[i] = stacks[i].mirror;

	long int n_cached_particles = 0;
	for (long int p = 0; p < n_part; p++)
	{
		scratch_entry_of_particle[p] = source_of_particle[p];
		const int32_t i = scratch_entry_of_particle[p];
		if (i >= 0 && scratch_entry_paths[i] != "")
			n_cached_particles++;
	}

	nr_on_scratch = n_cached_particles;

	if (verb > 0)
	{
		const double gb = 1024.0 * 1024 * 1024;
		std::cout << " + Scratch cache: " << nr_on_scratch << " of " << n_part
		          << " particles are read from " << fn_scratch << "."
		          << std::endl;
		std::ostringstream extra;
		extra << " + Scratch cache: " << n_stacks << " stacks, " << n_synced
		      << " copied (" << std::fixed << std::setprecision(2)
		      << (double) bytes_synced / gb << " Gb), " << n_skipped
		      << " not cached, " << n_removed << " removed (LRU).";
		std::cout << extra.str() << std::endl;
	}
}
