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
// Every source stack is resolved to its canonical absolute path (realpath,
// so symlinks and ".." are handled by the kernel) and mirrored under:
//
//   <scratch_dir>/relion_volatile/<project>/_absolute/<canonical source path>
//
// A whole stack is copied verbatim with copy_file_range() (16 MB read/write
// fallback), keeping the bytes, the slice numbering and the source mtime. A
// cached stack is a hit when its size and nanosecond mtime are exactly those
// of the source; anything else is copied again. The reader selects slices with
// the usual "<imgno>@<stack>" mechanism, so a job that uses several slices of
// one stack opens that stack once. Because the mirror is keyed by the resolved
// path, different spellings of the same file (relative, absolute, through a
// symlink) all share one cache entry.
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
// Cache-wide fill progress is appended to a hidden counter file at the cache
// root: each published stack adds its size, so all ranks and jobs on the node
// can report how much of the shared cache has been filled.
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
#include <system_error>
#include <unordered_map>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "src/exp_model.h"
#include "src/pipeline_control.h"

using namespace gravis;

namespace
{
	const long int NS_PER_SEC = 1000000000L;

	// strerror() need not be thread-safe; the copy loop formats errors from
	// several OpenMP threads at once.
	std::string errnoText(int err)
	{
		return std::error_code(err, std::generic_category()).message();
	}

	// Human-readable size for the cache log. RELION prints byte counts in
	// binary units elsewhere ("Gb"), so these are KiB/MiB/GiB as well.
	std::string formatBytes(long int nbytes)
	{
		const double kb = 1024.0;
		const double mb = kb * 1024.0;
		const double gb = mb * 1024.0;

		std::ostringstream os;
		os << std::fixed << std::setprecision(1);
		if ((double) nbytes >= gb)
			os << (double) nbytes / gb << " GB";
		else if ((double) nbytes >= mb)
			os << (double) nbytes / mb << " MB";
		else
			os << (double) nbytes / kb << " KB";
		return os.str();
	}

	std::string formatSpeed(long int nbytes, double seconds)
	{
		const double mbps = (seconds > 0)
		                  ? (double) nbytes / seconds / (1024.0 * 1024.0)
		                  : 0.0;
		std::ostringstream os;
		os << std::fixed;
		if (mbps >= 10.0)
			os << std::setprecision(0) << mbps;
		else
			os << std::setprecision(1) << mbps;
		os << " MB/s";
		return os.str();
	}

	std::string plural(long int n, const std::string &noun)
	{
		return std::to_string(n) + " " + noun + (n == 1 ? "" : "s");
	}

	bool isMainOmpThread()
	{
#ifdef _OPENMP
		return omp_get_thread_num() == 0;
#else
		return true;
#endif
	}

	// Official RELION progress-bar look, but with stack counts instead of the
	// time estimate: "123/456 stacks ....~~(,_,\"> [oo]".
	struct CountProgressBar
	{
		long total = 0;
		long last = -1;
		bool active = false;
	};

	void countProgressBarInit(CountProgressBar &bar, long total)
	{
		bar.total = total;
		bar.last = -1;
		bar.active = (total > 0);
		if (!bar.active)
			return;

		fprintf(stdout, "0/%ld stacks ", total);
		fprintf(stdout, "~~(,_,\">");
		for (int i = 1; i < 10; i++)
			fprintf(stdout, "      ");
		fprintf(stdout, "    [oo]");
		fflush(stdout);
	}

	void countProgressBarUpdate(CountProgressBar &bar, long done,
	                            const std::string &speed)
	{
		if (!bar.active)
			return;
		done = std::min(std::max(done, (long) 0), bar.total);
		if (done <= bar.last)
			return;
		bar.last = done;

		fprintf(stdout, "\r%ld/%ld stacks", done, bar.total);
		if (!speed.empty())
			fprintf(stdout, ", %s", speed.c_str());
		fprintf(stdout, " ");
		int i = (int) (60 * (1 - (float) (bar.total - done) / bar.total));
		while (i-- > 0)
			fprintf(stdout, ".");
		fprintf(stdout, "~~(,_,\">");

		if (done >= bar.total)
		{
			fprintf(stdout, " yum!\n");
			bar.active = false;
		}
		else
		{
			i = (int) (60 * (float) (bar.total - done) / bar.total);
			const char *cheese = "]";
			if (i >= 3)
				cheese = "[oo]";
			else if (i == 2)
				cheese = "oo]";
			else if (i == 1)
				cheese = "o]";
			while (i-- > 3)
				fprintf(stdout, " ");
			fprintf(stdout, "%s", cheese);
		}
		fflush(stdout);
	}

	// Cache-wide fill counter. Every process that publishes a stack appends
	// one record with the stack size; the progress line reads the file to
	// report progress across all ranks and jobs that share this node-local
	// cache. The file is hidden and lives at the cache root, so the LRU walk
	// (which only descends into project directories) never treats it as a
	// cache entry.
	const size_t FILL_RECORD_BYTES = sizeof(uint64_t);

	FileName fillCounterPath(const FileName &fn_root, const FileName &fn_cache)
	{
		if (fn_root == "" || fn_cache == "")
			return "";
		if (fn_cache.length() <= fn_root.length()
		    || fn_cache.compare(0, fn_root.length(), fn_root) != 0)
			return "";

		std::string name = fn_cache.substr(fn_root.length());
		while (!name.empty() && name[name.length() - 1] == '/')
			name.erase(name.length() - 1);
		if (name.empty() || name.find('/') != std::string::npos)
			return "";

		return fn_root + "." + name + ".fill";
	}

	int openFillCounter(const FileName &fn)
	{
		if (fn == "")
			return -1;
		const int fd = open(fn.c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0666);
		if (fd >= 0)
			fchmod(fd, 0666); // best effort when several users share the cache
		return fd;
	}

	// Consume complete records up to upto_size, advancing offset. Incomplete
	// trailing bytes (a torn write can only happen on I/O errors) are left for
	// the next call.
	bool readFillRecords(int fd, long int upto_size,
	                     long int &count, long int &bytes, long int &offset)
	{
		std::vector<uint64_t> buf(4096);
		while (offset + (long int) FILL_RECORD_BYTES <= upto_size)
		{
			const size_t want = std::min((size_t) (buf.size() * FILL_RECORD_BYTES),
			                             (size_t) (upto_size - offset));
			const ssize_t got = pread(fd, buf.data(), want, offset);
			if (got <= 0)
				return false;
			const size_t nrec = (size_t) got / FILL_RECORD_BYTES;
			if (nrec == 0)
				return false;
			for (size_t i = 0; i < nrec; i++)
				bytes += (long int) buf[i];
			count += (long int) nrec;
			offset += (long int) (nrec * FILL_RECORD_BYTES);
		}
		return true;
	}

	bool readFillStats(int fd, long int &count, long int &bytes, long int &offset)
	{
		struct stat st;
		if (fd < 0 || fstat(fd, &st) != 0)
			return false;
		count = 0;
		bytes = 0;
		offset = 0;
		return readFillRecords(fd, (long int) st.st_size, count, bytes, offset);
	}

	bool updateFillStats(int fd, long int &count, long int &bytes, long int &offset)
	{
		struct stat st;
		if (fd < 0 || fstat(fd, &st) != 0)
			return false;

		const long int size = (long int) st.st_size;
		if (size < offset)
		{
			// The counter was truncated or replaced; start over.
			count = 0;
			bytes = 0;
			offset = 0;
		}
		return readFillRecords(fd, size, count, bytes, offset);
	}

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

	// Resolve fn_source to its canonical absolute path and derive the mirror
	// path under _absolute/. Returns false when the source cannot be read, has
	// an extension the RELION reader would misinterpret, or cannot be mirrored
	// exactly.
	bool mirrorPath(const FileName &fn_project, const FileName &fn_source, bool is_3D,
	                FileName &fn_canonical, FileName &fn_mirror)
	{
		const FileName source = fn_source.removeFileFormat();

		const std::string ext = source.getExtension();
		const bool ext_ok = is_3D ? (ext == "mrc" || ext == "map") : (ext == "mrcs");
		if (!ext_ok)
			return false;

		// realpath() resolves symlinks and ".." against the current working
		// directory, so the mirror is stable and unambiguous.
		char *resolved = ::realpath(source.c_str(), NULL);
		if (resolved == NULL)
			return false;
		fn_canonical = resolved;
		std::free(resolved);

		const std::string &path = fn_canonical;
		if (path.empty() || path[0] != '/')
			return false;

		// One component longer than 200 bytes could exceed NAME_MAX on the
		// scratch file system.
		const size_t slash = path.rfind('/');
		if (slash == std::string::npos || path.length() - slash - 1 > 200)
			return false;

		fn_mirror = fn_project;
		fn_mirror += "_absolute";
		fn_mirror += path;
		return true;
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
	                    std::vector<char> &buf, std::string &error)
	{
		error.clear();
		int fd_in = -1;
#ifdef O_NOATIME
		// Avoid an atime update on the source (a metadata write on NFS/HDD).
		// Fall back for any error: some file systems reject O_NOATIME.
		fd_in = open(fn_src.c_str(), O_RDONLY | O_CLOEXEC | O_NOATIME);
		if (fd_in < 0)
#endif
			fd_in = open(fn_src.c_str(), O_RDONLY | O_CLOEXEC);
		if (fd_in < 0)
		{
			error = std::string("open source: ") + errnoText(errno);
			close(fd);
			unlink(fn_tmp.c_str());
			return false;
		}

		FILE *fin = fdopen(fd_in, "rb");
		if (!fin)
		{
			error = std::string("open source stream: ") + errnoText(errno);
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
			error = std::string("open cache stream: ") + errnoText(errno);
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
			{
				ok = false;
				error = "read/write error";
			}
		}

		if (fclose(fout) != 0)
		{
			ok = false;
			if (error.empty())
				error = std::string("flush cache file: ") + errnoText(errno);
		}

		// The copy must be byte-identical to the source snapshot the hit test
		// used. If the source changed while we were reading it, discard the
		// copy instead of publishing it under an old mtime.
		if (ok)
		{
			struct stat st;
			if (fstat(fileno(fin), &st) != 0)
			{
				ok = false;
				error = std::string("stat source: ") + errnoText(errno);
			}
			else if ((long int) st.st_size != (long int) size
			         || stampOf(st).mtime_ns != mtime_ns)
			{
				ok = false;
				error = "source changed during copy";
			}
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
			{
				ok = false;
				error = std::string("set cache mtime: ") + errnoText(errno);
			}
		}

		if (ok && rename(fn_tmp.c_str(), fn_dest.c_str()) != 0)
		{
			ok = false;
			error = std::string("publish: ") + errnoText(errno);
		}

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
				continue; // already gone; the snapshot may already count it as free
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

	// True when fn_lease is the only live lease on this node. Used to decide
	// whether the append-only fill counter can be restarted safely.
	bool onlyLiveLeaseIs(const FileName &fn_root, const FileName &fn_lease)
	{
		bool saw_ours = false;
		std::vector<std::string> names;
		readDir(leasesDir(fn_root), names);

		for (const std::string &name : names)
		{
			const FileName fn = leasesDir(fn_root) + name;
			const int fd = open(fn.c_str(), O_RDONLY | O_CLOEXEC);
			if (fd < 0)
				continue;
			const bool live = !flockNoBlock(fd);
			close(fd);
			if (!live)
				continue;
			if (fn == fn_lease)
				saw_ours = true;
			else
				return false;
		}
		return saw_ours;
	}

	// Restart the fill-counter history when it has grown large and no other
	// job is running. Without this the file grows by one record per published
	// stack forever, and every job start has to sum the whole history.
	void compactFillCounter(const FileName &fn_fill, const FileName &fn_root,
	                        const FileName &fn_lease)
	{
		const long int compact_above = 1L << 20; // ~131k records
		if (fn_fill == "")
			return;

		struct stat st;
		if (stat(fn_fill.c_str(), &st) != 0 || (long int) st.st_size < compact_above)
			return;
		if (!onlyLiveLeaseIs(fn_root, fn_lease))
			return;

		const int fd = open(fn_fill.c_str(), O_WRONLY | O_TRUNC | O_CLOEXEC);
		if (fd >= 0)
			close(fd);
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
	if (clean == "leases")
		clean += "_project"; // reserved for the lease files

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

	if (pipeline_control_check_abort_job())
		return;

	openScratchCache();
	if (scratch_lease_fd < 0)
		return;

	// Shared cache-wide fill counter (see fillCounterPath()). The baseline is
	// read before the stat pass; updates then continue from that file offset.
	const FileName fn_fill_counter = fillCounterPath(fn_scratch_root, fn_scratch);
	compactFillCounter(fn_fill_counter, fn_scratch_root, fn_scratch_lease);
	int fill_fd = openFillCounter(fn_fill_counter);
	long int fill_base_count = 0, fill_base_bytes = 0;
	long int fill_seen_count = 0, fill_seen_bytes = 0, fill_offset = 0;
	bool use_fill_counter = false;
	long int fill_start_ns = 0;
	if (fill_fd >= 0 && verb > 0)
	{
		use_fill_counter = readFillStats(fill_fd, fill_base_count, fill_base_bytes, fill_offset);
		fill_seen_count = fill_base_count;
		fill_seen_bytes = fill_base_bytes;
		if (use_fill_counter)
			fill_start_ns = nowNs();
	}

	// One record per distinct source stack, plus the per-particle mapping.
	struct SourceStack
	{
		FileName clean;     // canonical source path, without @imgno and :format
		FileName mirror;    // cache path
		long int size = 0;
		long int mtime_ns = 0;
		bool stat_ok = false;
		bool is_ctf = false; // rlnCtfImage volume rather than particle data
	};

	std::vector<SourceStack> stacks;
	std::vector<int32_t> source_of_particle(n_part, -1);
	std::unordered_map<std::string, int32_t> index_of_name;   // cleaned name -> entry
	std::unordered_map<std::string, int32_t> index_of_mirror; // mirror path -> entry

	// Map a source stack to its cache entry; -1 means it is not cached (missing
	// file or unsupported format). Different spellings that resolve to the same
	// canonical file share one entry.
	auto cacheEntryFor = [&](const FileName &fn_stack, bool file_is_3D, bool is_ctf) -> int32_t
	{
		const FileName clean = fn_stack.removeFileFormat();
		const auto known = index_of_name.find(clean);
		if (known != index_of_name.end())
			return known->second;

		int32_t entry = -1;
		FileName canonical, mirror;
		if (mirrorPath(fn_scratch, clean, file_is_3D, canonical, mirror))
		{
			const auto shared = index_of_mirror.find(mirror);
			if (shared != index_of_mirror.end())
			{
				entry = shared->second;
			}
			else
			{
				entry = (int32_t) stacks.size();
				SourceStack s;
				s.clean = canonical;
				s.mirror = mirror;
				s.is_ctf = is_ctf;
				stacks.push_back(s);
				index_of_mirror.emplace(mirror, entry);
			}
		}
		index_of_name.emplace(clean, entry);
		return entry;
	};

	for (long int p = 0; p < n_part; p++)
	{
		FileName fn_stack = particles[p].name;
		long int imgno = 0;
		fn_stack.decompose(imgno, fn_stack);
		if (whole_file)
			imgno = 0;
		else if (imgno < 1)
			imgno = 1;

		source_of_particle[p] = cacheEntryFor(fn_stack, is_3D, false);
		scratch_imgno_of_particle[p] = (int32_t) imgno;
	}

	// For 3D CTF correction every particle also has an rlnCtfImage volume.
	// Cache it like the particle data, with its own per-particle mapping.
	// Jobs that do not use CTF correction skip it, so they never touch those
	// files on the source.
	if (is_3D && do_ctf_image)
	{
		for (long int p = 0; p < n_part; p++)
		{
			FileName fn_ctf;
			if (!MDimg.getValue(EMDL_CTF_IMAGE, fn_ctf, p) || fn_ctf == "")
				REPORT_ERROR("ERROR: missing rlnCtfImage for particle "
				             + integerToString(p) + " while filling the scratch cache");

			FileName ctf_stack = fn_ctf;
			long int ctf_imgno = 0;
			ctf_stack.decompose(ctf_imgno, ctf_stack);

			scratch_ctf_entry_of_particle[p] = cacheEntryFor(ctf_stack, true, true);
			scratch_ctf_imgno_of_particle[p] = (ctf_imgno > 0) ? (int32_t) ctf_imgno : 0;
		}
	}

	long int n_data_uncacheable = 0, n_ctf_uncacheable = 0;
	for (long int p = 0; p < n_part; p++)
	{
		if (source_of_particle[p] < 0)
			n_data_uncacheable++;
		if (is_3D && do_ctf_image && scratch_ctf_entry_of_particle[p] < 0)
			n_ctf_uncacheable++;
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

		const FileStamp src = statFile(s.clean);
		if (!src.ok)
			continue;

		s.stat_ok = true;
		s.size = src.size;
		s.mtime_ns = src.mtime_ns;

		const FileStamp dst = statFile(s.mirror);
		if (matchesSource(dst, s.size, s.mtime_ns) && touchAtime(s.mirror))
			present[i] = 1;
	}

	// Totals and pre-copy cache state for the log. Files whose source could
	// not be stat'ed have no size and are reported separately.
	long int n_data_files = 0, n_ctf_files = 0;
	long int n_data_cached_before = 0, n_ctf_cached_before = 0;
	long int n_unavailable = 0;
	long int total_bytes = 0;
	for (long int i = 0; i < n_stacks; i++)
	{
		const SourceStack &s = stacks[i];
		if (s.is_ctf)
			n_ctf_files++;
		else
			n_data_files++;

		if (!s.stat_ok)
		{
			n_unavailable++;
			continue;
		}
		total_bytes += s.size;
		if (present[i])
		{
			if (s.is_ctf)
				n_ctf_cached_before++;
			else
				n_data_cached_before++;
		}
	}

	const bool cache_ctf = (is_3D && do_ctf_image);
	const std::string data_noun = is_tomo ? "tilt-series stack"
	                            : (is_3D ? "volume file" : "image stack");

	long int needed_bytes = 0;
	long int n_data_to_sync = 0, n_ctf_to_sync = 0;
	std::vector<long int> to_sync;
	for (long int i = 0; i < n_stacks; i++)
	{
		if (!stacks[i].stat_ok || present[i])
			continue;
		needed_bytes += stacks[i].size;
		if (stacks[i].is_ctf)
			n_ctf_to_sync++;
		else
			n_data_to_sync++;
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
	long int sync_bytes = 0;
	long int n_data_sync = 0, n_ctf_sync = 0;
	for (long int i : to_sync)
	{
		SourceStack &s = stacks[i];
		if (s.size < 0 || (long int) s.size > available)
			continue;
		available -= s.size;
		sync_bytes += s.size;
		if (s.is_ctf)
			n_ctf_sync++;
		else
			n_data_sync++;
		sync.push_back((int) i);
	}

	if (verb > 0)
	{
		std::cout << " + Scratch cache: " << plural(n_part, "particle")
		          << " in " << plural(n_data_files, data_noun);
		if (cache_ctf)
			std::cout << " + " << plural(n_ctf_files, "CTF image");
		std::cout << " (" << formatBytes(total_bytes) << ")" << std::endl;

		std::cout << " + Scratch cache: already cached: "
		          << plural(n_data_cached_before, data_noun);
		if (cache_ctf)
			std::cout << " + " << plural(n_ctf_cached_before, "CTF image");

		if (sync.size() < to_sync.size())
		{
			std::cout << "; space is short: only " << sync.size() << " of "
			          << to_sync.size() << " missing files ("
			          << formatBytes(sync_bytes);
			if (cache_ctf)
				std::cout << ": " << plural(n_data_sync, data_noun)
				          << " + " << plural(n_ctf_sync, "CTF image");
			std::cout << ") fit; "
			          << plural((long int) (to_sync.size() - sync.size()), "file")
			          << " will be read from source";
		}
		else if (sync.empty())
			std::cout << "; nothing to copy";
		else if (cache_ctf)
			std::cout << "; to copy: " << plural((long int) sync.size(), "file")
			          << " (" << formatBytes(sync_bytes) << ": "
			          << plural(n_data_to_sync, data_noun) << " + "
			          << plural(n_ctf_to_sync, "CTF image") << ")";
		else
			std::cout << "; to copy: " << plural((long int) sync.size(), data_noun)
			          << " (" << formatBytes(sync_bytes) << ")";

		std::cout << "; " << formatBytes(free_bytes) << " free";
		if (keep_bytes > 0)
			std::cout << " (reserving " << formatBytes(keep_bytes) << ")";
		if (n_unavailable > 0)
			std::cout << "; " << plural(n_unavailable, "file")
			          << " unavailable on source";
		if (n_data_uncacheable > 0)
			std::cout << "; data files for "
			          << plural(n_data_uncacheable, "particle")
			          << " are not cacheable";
		if (n_ctf_uncacheable > 0)
			std::cout << "; CTF images for "
			          << plural(n_ctf_uncacheable, "particle")
			          << " are not cacheable";
		std::cout << std::endl;
	}

	// Some of this process's queued stacks may have been published by other
	// ranks after our stat pass. Re-check them now, both to avoid duplicate
	// work and to keep the bar's total aligned with the shared counter.
	std::atomic<bool> aborted(false);
	if (!sync.empty())
	{
		#pragma omp parallel for schedule(dynamic, 8)
		for (long int r = 0; r < (long int) sync.size(); r++)
		{
			const int i = sync[r];
			if (present[i])
				continue;
			SourceStack &s = stacks[i];
			const FileStamp st = statFile(s.mirror);
			if (matchesSource(st, s.size, s.mtime_ns) && touchAtime(s.mirror))
				present[i] = 1;
		}
	}

	long int n_sync_remaining = 0;
	for (const int i : sync)
		if (!present[i])
			n_sync_remaining++;

	long int fill_total = 0;
	if (use_fill_counter && n_sync_remaining > 0)
	{
		if (!updateFillStats(fill_fd, fill_seen_count, fill_seen_bytes, fill_offset))
			use_fill_counter = false;
		else
		{
			// Rebase the counter after the re-check: stacks filled by other
			// ranks before this point are already reflected in n_sync_remaining.
			fill_base_count = fill_seen_count;
			fill_base_bytes = fill_seen_bytes;
			fill_start_ns = nowNs();
			fill_total = n_sync_remaining;
		}
	}
	const bool show_progress = (verb > 0 && fill_total > 0);
	CountProgressBar cache_bar;
	if (show_progress)
		countProgressBarInit(cache_bar, (long) fill_total);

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
	std::unordered_map<std::string, long int> cache_copy_errors;

	long int last_progress_ns = nowNs();

	#pragma omp parallel
	{
		std::vector<char> buf;

		#pragma omp for schedule(dynamic, 1)
		for (long int k = 0; k < (long int) sync.size(); k++)
		{
			if ((k & 0xff) == 0 && pipeline_control_check_abort_job())
				aborted.store(true);
			if (aborted.load())
				continue;

			// Official RELION bar, driven by the cache-wide counter. Only one
			// thread touches it, and only when the value advances.
			if (show_progress && isMainOmpThread())
			{
				const long int now = nowNs();
				if (now - last_progress_ns >= 2 * NS_PER_SEC)
				{
					last_progress_ns = now;
					updateFillStats(fill_fd, fill_seen_count, fill_seen_bytes, fill_offset);
					const long int done = std::min(
						std::max(fill_seen_count - fill_base_count, (long int) 0),
						fill_total);
					const long int done_bytes = std::max(
						fill_seen_bytes - fill_base_bytes, (long int) 0);
					const double secs = (fill_start_ns > 0)
					                  ? (double) (now - fill_start_ns) / NS_PER_SEC
					                  : 0.0;
					countProgressBarUpdate(cache_bar, (long) done,
					                       (secs > 0)
					                       ? formatSpeed(done_bytes, secs)
					                       : "");
				}
			}

			const int i = sync[k];
			const SourceStack &s = stacks[i];

			// Another job may have published this stack between the hit test
			// and now; re-use it instead of copying the same bytes again.
			const FileStamp published = statFile(s.mirror);
			if (matchesSource(published, s.size, s.mtime_ns) && touchAtime(s.mirror))
			{
				present[i] = 1;
				continue;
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
			{
				if (verb > 1)
				{
					const std::string reason =
						std::string("claim: ") + errnoText(errno);
					#pragma omp critical(cache_copy_errors)
					cache_copy_errors[reason]++;
				}
				continue;
			}

			// A peer may have published the stack after the hit test but before
			// we created our claim: re-use it instead of copying it twice.
			const FileStamp just_published = statFile(s.mirror);
			if (matchesSource(just_published, s.size, s.mtime_ns)
			    && touchAtime(s.mirror))
			{
				close(fd);
				unlink(fn_tmp.c_str());
				present[i] = 1;
				continue;
			}

			std::string copy_error;
			if (copyWholeStack(s.clean, fn_tmp, fd, s.mirror,
			                   (size_t) s.size, s.mtime_ns, buf, copy_error))
			{
				copied[i] = 1;
				if (fill_fd >= 0)
				{
					const uint64_t record = (uint64_t) s.size;
					ssize_t wr;
					do
					{
						wr = ::write(fill_fd, &record, sizeof(record));
					} while (wr < 0 && errno == EINTR);
				}
			}
			else if (verb > 1)
			{
				const std::string reason =
					copy_error.empty() ? std::string("unknown") : copy_error;
				#pragma omp critical(cache_copy_errors)
				cache_copy_errors[reason]++;
			}
		}
	}

	// A stack that another job was copying may have been published by now.
	for (const int i : sync)
	{
		if (!busy[i] || present[i])
			continue;
		const FileStamp st = statFile(stacks[i].mirror);
		if (matchesSource(st, stacks[i].size, stacks[i].mtime_ns)
		    && touchAtime(stacks[i].mirror))
			present[i] = 1;
	}

	for (const int i : sync)
	{
		if (copied[i])
			present[i] = 1;
	}

	// Retry stacks that are still missing: another rank may have been copying
	// them, or the first attempt hit a transient I/O error. The source is
	// assumed immutable while the job runs, so the original size/mtime stamp
	// remains the hit key.
	std::vector<int> retry;
	for (const int i : sync)
		if (!present[i])
			retry.push_back(i);

	for (int attempt = 0; attempt < 3 && !retry.empty() && !aborted.load(); attempt++)
	{
		::sleep(1);
		if (pipeline_control_check_abort_job())
		{
			aborted.store(true);
			break;
		}

		#pragma omp parallel
		{
			std::vector<char> buf;

			#pragma omp for schedule(dynamic, 1)
			for (long int r = 0; r < (long int) retry.size(); r++)
			{
				if ((r & 0xff) == 0 && pipeline_control_check_abort_job())
					aborted.store(true);
				if (aborted.load())
					continue;

				const int i = retry[r];
				SourceStack &s = stacks[i];

				const FileStamp dst = statFile(s.mirror);
				if (matchesSource(dst, s.size, s.mtime_ns) && touchAtime(s.mirror))
				{
					present[i] = 1;
					continue;
				}

				const FileName fn_tmp = claimPath(s.mirror);
				const int fd = claimEntry(fn_tmp);
				if (fd < 0)
				{
					if (fd == -2 && verb > 1)
					{
						const std::string reason =
							std::string("claim: ") + errnoText(errno);
						#pragma omp critical(cache_copy_errors)
						cache_copy_errors[reason]++;
					}
					continue;
				}

				const FileStamp just_published = statFile(s.mirror);
				if (matchesSource(just_published, s.size, s.mtime_ns)
				    && touchAtime(s.mirror))
				{
					close(fd);
					unlink(fn_tmp.c_str());
					present[i] = 1;
					continue;
				}

				std::string copy_error;
				if (copyWholeStack(s.clean, fn_tmp, fd, s.mirror,
				                   (size_t) s.size, s.mtime_ns, buf, copy_error))
				{
					present[i] = 1;
					if (fill_fd >= 0)
					{
						const uint64_t record = (uint64_t) s.size;
						ssize_t wr;
						do
						{
							wr = ::write(fill_fd, &record, sizeof(record));
						} while (wr < 0 && errno == EINTR);
					}
				}
				else if (verb > 1)
				{
					const std::string reason =
						copy_error.empty() ? std::string("unknown") : copy_error;
					#pragma omp critical(cache_copy_errors)
					cache_copy_errors[reason]++;
				}
			}
		}

		std::vector<int> still;
		for (const int i : retry)
			if (!present[i])
				still.push_back(i);
		retry.swap(still);
	}

	// Final snapshot of the shared cache. Another rank may have published a
	// stack after the re-check above; using it here keeps the reported cache
	// state and the per-particle mapping consistent. This also covers
	// space-skipped entries: if another rank cached them, this process can use
	// them too.
	if (!aborted.load())
	{
		for (long int i = 0; i < n_stacks; i++)
		{
			if (present[i] || !stacks[i].stat_ok)
				continue;
			const FileStamp st = statFile(stacks[i].mirror);
			if (matchesSource(st, stacks[i].size, stacks[i].mtime_ns)
			    && touchAtime(stacks[i].mirror))
				present[i] = 1;
		}
	}

	long int n_present_final = 0;
	for (long int i = 0; i < n_stacks; i++)
		if (present[i])
			n_present_final++;
	const bool all_cached = (n_present_final == n_stacks);

	long int fill_count = 0, fill_bytes = 0;
	double fill_seconds = 0.0;
	if (use_fill_counter)
	{
		updateFillStats(fill_fd, fill_seen_count, fill_seen_bytes, fill_offset);
		fill_count = std::max(fill_seen_count - fill_base_count, (long int) 0);
		fill_bytes = std::max(fill_seen_bytes - fill_base_bytes, (long int) 0);
		if (fill_start_ns > 0)
			fill_seconds = (double) (nowNs() - fill_start_ns) / NS_PER_SEC;
	}
	if (fill_fd >= 0)
	{
		close(fill_fd);
		fill_fd = -1;
	}

	if (show_progress)
	{
		long int done = std::min(
			std::max(fill_seen_count - fill_base_count, (long int) 0), fill_total);
		if (all_cached)
			done = fill_total; // the cache is complete; cover the rebase window
		countProgressBarUpdate(cache_bar, (long) done,
		                       (fill_seconds > 0)
		                       ? formatSpeed(fill_bytes, fill_seconds)
		                       : "");
		if (done < fill_total)
			fprintf(stdout, "\n");
		fflush(stdout);
	}

	scratch_entry_paths.assign(n_stacks, "");
	for (long int i = 0; i < n_stacks; i++)
		if (present[i])
			scratch_entry_paths[i] = stacks[i].mirror;

	long int n_cached_particles = 0;
	long int n_cached_ctf_particles = 0;
	long int n_full_particles = 0;
	for (long int p = 0; p < n_part; p++)
	{
		scratch_entry_of_particle[p] = source_of_particle[p];
		const int32_t i = scratch_entry_of_particle[p];
		const bool data_cached = (i >= 0 && scratch_entry_paths[i] != "");

		bool ctf_cached = true;
		if (cache_ctf)
		{
			const int32_t c = scratch_ctf_entry_of_particle[p];
			ctf_cached = (c >= 0 && scratch_entry_paths[c] != "");
			if (ctf_cached)
				n_cached_ctf_particles++;
		}

		if (data_cached)
			n_cached_particles++;
		if (data_cached && ctf_cached)
			n_full_particles++;
	}

	long int n_data_cached_final = 0, n_ctf_cached_final = 0;
	long int cached_bytes_final = 0;
	for (long int i = 0; i < n_stacks; i++)
	{
		if (!present[i])
			continue;
		cached_bytes_final += stacks[i].size;
		if (stacks[i].is_ctf)
			n_ctf_cached_final++;
		else
			n_data_cached_final++;
	}

	nr_on_scratch = n_cached_particles;

	if (verb > 0)
	{
		const long int n_data_missing = n_data_files - n_data_cached_final;
		const long int n_ctf_missing = n_ctf_files - n_ctf_cached_final;
		const long int n_not_cached = n_data_missing + n_ctf_missing;
		const long int n_cached_files = n_data_cached_final + n_ctf_cached_final;

		if (!sync.empty() || n_not_cached > 0 || aborted.load())
		{
			std::cout << " + Scratch cache: ";
			if (n_not_cached == 0)
				std::cout << "all " << n_stacks << " cacheable files cached";
			else
				std::cout << n_cached_files << " of " << n_stacks
				          << " cacheable files cached";
			std::cout << " (" << formatBytes(cached_bytes_final) << ")";
			if (!sync.empty() && use_fill_counter && fill_total > 0
			    && fill_count > 0 && fill_seconds > 0)
			{
				const long int filled_files = std::min(fill_count, fill_total);
				std::cout << "; filled " << plural(filled_files, "file")
				          << " (cache-wide) in " << std::fixed << std::setprecision(1)
				          << fill_seconds << " s ("
				          << formatSpeed(fill_bytes, fill_seconds) << ")";
			}
			if (n_not_cached > 0)
			{
				std::cout << "; " << n_not_cached << " not cached ("
				          << plural(n_data_missing, data_noun);
				if (cache_ctf)
					std::cout << " + " << plural(n_ctf_missing, "CTF image");
				std::cout << ")";
			}
			if (aborted.load())
				std::cout << "; aborted";
			std::cout << std::endl;
		}

		if (n_part > 0)
		{
			std::cout << " + Scratch cache: ";
			if (n_full_particles == n_part)
				std::cout << "all " << n_part << " particles read from cache";
			else
			{
				std::cout << n_full_particles << " of " << n_part
				          << " particles fully cached";
				if (cache_ctf)
					std::cout << " (data: " << n_cached_particles
					          << ", CTF: " << n_cached_ctf_particles << ")";
				std::cout << "; " << (n_part - n_full_particles)
				          << " read at least partially from source";
			}
			std::cout << std::endl;
		}
	}

	if (verb > 1 && !cache_copy_errors.empty())
	{
		std::cout << " + Scratch cache: copy failures:";
		for (const auto &entry : cache_copy_errors)
			std::cout << " " << entry.second << " x " << entry.first << ";";
		std::cout << std::endl;
	}
}
