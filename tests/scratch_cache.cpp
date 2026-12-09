// Tests for the scratch-disk particle cache.
//
// These tests build tiny MRC stacks by hand and exercise the public
// Experiment cache API. Cache entries are whole source stacks copied
// verbatim, so the tests check stack-level copies, "<imgno>@<stack>" names,
// mirrored paths, re-use and refresh, whole-file 3D/tilt copies, LRU deletion
// when space is short, and concurrent fills.

#include <catch2/catch.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include "src/exp_model.h"

namespace
{
	// A temporary directory that removes itself again.
	class TempDir
	{
	public:
		TempDir()
		{
			char tmpl[] = "/tmp/relion_scratch_test_XXXXXX";
			char *dir = mkdtemp(tmpl);
			if (dir == NULL)
				throw std::runtime_error("mkdtemp failed");
			path = dir;
		}

		~TempDir()
		{
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}

		std::string path;
	};

	// Temporarily run from a directory, so relative source paths can be tested.
	class CwdGuard
	{
	public:
		CwdGuard(const std::string &path)
			: old(std::filesystem::current_path())
		{
			std::filesystem::current_path(path);
		}

		~CwdGuard()
		{
			std::filesystem::current_path(old);
		}

	private:
		std::filesystem::path old;
	};

	void putInt32(char *header, int offset, int32_t value)
	{
		memcpy(header + offset, &value, sizeof(value));
	}

	void writeFloatStack(const std::string &fn, int nx, int ny, int nz,
	                     const std::vector<float> &data)
	{
		char header[1024] = {};
		putInt32(header,  0, nx);
		putInt32(header,  4, ny);
		putInt32(header,  8, nz);
		putInt32(header, 12, 2); // float32
		putInt32(header, 28, nx);
		putInt32(header, 32, ny);
		putInt32(header, 36, nz);

		float amin = data.empty() ? 0.0f : *std::min_element(data.begin(), data.end());
		float amax = data.empty() ? 0.0f : *std::max_element(data.begin(), data.end());
		float amean = 0.0f;
		for (float v : data)
			amean += v;
		if (!data.empty())
			amean /= (float) data.size();
		memcpy(header + 76, &amin, 4);
		memcpy(header + 80, &amax, 4);
		memcpy(header + 84, &amean, 4);

		std::ofstream out(fn, std::ios::binary | std::ios::trunc);
		out.write(header, sizeof(header));
		out.write(reinterpret_cast<const char *>(data.data()),
		          (std::streamsize) (data.size() * sizeof(float)));
	}

	std::vector<char> readBytes(const std::string &fn, size_t offset, size_t nbytes)
	{
		std::ifstream in(fn, std::ios::binary);
		std::vector<char> buf(nbytes);
		if (!in)
			return std::vector<char>();
		in.seekg((std::streamoff) offset);
		in.read(buf.data(), (std::streamsize) nbytes);
		if ((size_t) in.gcount() != nbytes)
			return std::vector<char>();
		return buf;
	}

	int32_t readInt32(const std::string &fn, int offset)
	{
		char b[4] = {};
		std::ifstream in(fn, std::ios::binary);
		in.seekg(offset);
		in.read(b, 4);
		int32_t v = 0;
		memcpy(&v, b, 4);
		return v;
	}

	bool sameBytes(const std::vector<char> &a, const std::vector<char> &b)
	{
		return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
	}

	ino_t inodeOf(const std::string &fn)
	{
		struct stat st;
		if (stat(fn.c_str(), &st) != 0)
			return 0;
		return st.st_ino;
	}

	void setMtime(const std::string &fn, long int ns_since_epoch)
	{
		struct timespec ts[2];
		ts[0].tv_sec = 0;
		ts[0].tv_nsec = UTIME_OMIT;
		ts[1].tv_sec = (time_t) (ns_since_epoch / 1000000000L);
		ts[1].tv_nsec = (long) (ns_since_epoch % 1000000000L);
		if (utimensat(AT_FDCWD, fn.c_str(), ts, 0) != 0)
			throw std::runtime_error("utimensat failed");
	}

	// Cache files keep the source mtime, so last use is tracked with atime.
	void setAtime(const std::string &fn, long int ns_since_epoch)
	{
		struct timespec ts[2];
		ts[0].tv_sec = (time_t) (ns_since_epoch / 1000000000L);
		ts[0].tv_nsec = (long) (ns_since_epoch % 1000000000L);
		ts[1].tv_sec = 0;
		ts[1].tv_nsec = UTIME_OMIT;
		if (utimensat(AT_FDCWD, fn.c_str(), ts, 0) != 0)
			throw std::runtime_error("utimensat failed");
	}

	void addSliceParticles(Experiment &exp, const std::string &stack, int nr_slices)
	{
		for (int i = 1; i <= nr_slices; i++)
		{
			ExpParticle particle;
			particle.id = i - 1;
			// RELION particle names are "<image number>@<stack>".
			particle.name = std::to_string(i) + "@" + stack;
			particle.tomogram_id = 0;
			particle.group_id = 0;
			particle.optics_group = 0;
			particle.optics_group_id = i - 1;
			particle.random_subset = 0;
			exp.particles.push_back(particle);
			exp.sorted_idx.push_back(i - 1);
		}
	}

	struct TestCacheOptions
	{
		RFLOAT keep_free_Gb = 0;
	};

	void prepare(Experiment &exp, const std::string &scratch,
	             const std::string &project, const TestCacheOptions &opts,
	             bool do_ctf_image = false)
	{
		exp.setScratchDirectory(scratch, project, 0);
		exp.copyParticlesToScratch(0, opts.keep_free_Gb, do_ctf_image);
	}

	size_t countCacheFiles(const std::string &scratch, const std::string &project)
	{
		size_t n = 0;
		std::error_code ec;
		const std::string dir = scratch + "/relion_volatile/" + project;
		for (std::filesystem::recursive_directory_iterator it(dir, ec), end;
		     it != end; it.increment(ec))
		{
			if (ec)
				break;
			if (!it->is_regular_file())
				continue;
			if (it->path().filename() == "CACHE_INFO")
				continue;
			n++;
		}
		return n;
	}

	// getImageNameOnScratch() returns "<imgno>@<cached stack>".
	std::string cachedImage(Experiment &exp, long int part_id)
	{
		FileName fn;
		if (!exp.getImageNameOnScratch(part_id, fn))
			throw std::runtime_error("particle is not on scratch");
		return fn;
	}

	long int freeBytes(const std::string &dir)
	{
		struct statvfs vfs;
		if (statvfs(dir.c_str(), &vfs) != 0)
			return 0;
		return (long int) vfs.f_bsize * (long int) vfs.f_bavail;
	}

	std::string cachedFile(const std::string &name)
	{
		const size_t at = name.find('@');
		return at == std::string::npos ? name : name.substr(at + 1);
	}

	std::string cachedFile(Experiment &exp, long int part_id)
	{
		return cachedFile(cachedImage(exp, part_id));
	}

	std::string cachedCtf(Experiment &exp, long int part_id)
	{
		FileName fn;
		if (!exp.getImageNameOnScratch(part_id, fn, true))
			throw std::runtime_error("particle CTF volume is not on scratch");
		return fn;
	}

	std::vector<char> wholeFile(const std::string &fn)
	{
		const std::uintmax_t size = std::filesystem::file_size(fn);
		return readBytes(fn, 0, (size_t) size);
	}
}

TEST_CASE("scratch cache copies whole stacks and reuses them", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack = tmp.path + "/stack.mrcs";

	std::vector<float> data(3 * 4 * 4);
	for (size_t i = 0; i < data.size(); i++)
		data[i] = (float) i * 0.5f;
	writeFloatStack(stack, 4, 4, 3, data);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	std::string paths[3];
	ino_t inode = 0;

	{
		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack, 3);
		prepare(exp, scratch, "testcache", opts);

		REQUIRE(exp.nr_on_scratch == 3);
		REQUIRE(countCacheFiles(scratch, "testcache") == 1);

		for (int i = 0; i < 3; i++)
		{
			REQUIRE(cachedImage(exp, i) == std::to_string(i + 1) + "@" + cachedFile(exp, i));
			paths[i] = cachedFile(exp, i);
			REQUIRE(std::filesystem::exists(paths[i]));
		}
		REQUIRE(paths[0] == paths[1]);
		REQUIRE(paths[0] == paths[2]);

		// The cached file is a verbatim copy: the source header (nz = 3) is
		// preserved and the whole stack is byte-for-byte identical.
		REQUIRE(readInt32(paths[0], 8) == 3);   // nz
		REQUIRE(readInt32(paths[0], 36) == 3);  // mz
		REQUIRE(readInt32(paths[0], 92) == 0);  // nsymbt
		REQUIRE(readInt32(paths[0], 12) == 2);  // mode
		REQUIRE(sameBytes(wholeFile(paths[0]), wholeFile(stack)));

		REQUIRE(paths[0].size() > 5);
		REQUIRE(paths[0].substr(paths[0].size() - 5) == ".mrcs");

		inode = inodeOf(paths[0]);
		REQUIRE(inode != 0);
	}

	// A second job using the same sources must reuse the stack in place.
	{
		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack, 3);
		prepare(exp, scratch, "testcache", opts);

		REQUIRE(exp.nr_on_scratch == 3);
		REQUIRE(countCacheFiles(scratch, "testcache") == 1);
		REQUIRE(inodeOf(cachedFile(exp, 0)) == inode);
	}
}

TEST_CASE("whole stack is stored once for duplicate particles", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack = tmp.path + "/stack.mrcs";

	std::vector<float> data(2 * 4 * 4, 1.0f);
	writeFloatStack(stack, 4, 4, 2, data);

	Experiment exp;
	exp.is_3D = false;
	exp.is_tomo = false;

	// Four particles that only refer to two distinct slices.
	const int slices[4] = {1, 1, 2, 2};
	for (int i = 0; i < 4; i++)
	{
		ExpParticle particle;
		particle.id = i;
		particle.name = std::to_string(slices[i]) + "@" + stack;
		particle.optics_group = 0;
		particle.group_id = 0;
		particle.optics_group_id = i;
		exp.particles.push_back(particle);
		exp.sorted_idx.push_back(i);
	}

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;
	prepare(exp, scratch, "testcache", opts);

	REQUIRE(exp.nr_on_scratch == 4);
	REQUIRE(countCacheFiles(scratch, "testcache") == 1);
	REQUIRE(cachedImage(exp, 0) == "1@" + cachedFile(exp, 0));
	REQUIRE(cachedImage(exp, 1) == "1@" + cachedFile(exp, 1));
	REQUIRE(cachedImage(exp, 2) == "2@" + cachedFile(exp, 2));
	REQUIRE(cachedImage(exp, 3) == "2@" + cachedFile(exp, 3));
	REQUIRE(cachedFile(exp, 0) == cachedFile(exp, 3));
}

TEST_CASE("cache mirrors canonical absolute source paths", "[scratch]")
{
	TempDir tmp;
	const std::string stack_rel = "Particles/job001/stack.mrcs";
	std::filesystem::create_directories(tmp.path + "/Particles/job001");

	std::vector<float> data(2 * 4 * 4, 7.0f);
	writeFloatStack(tmp.path + "/" + stack_rel, 4, 4, 2, data);

	const std::string scratch = tmp.path + "/scratch";
	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	CwdGuard cwd(tmp.path);

	Experiment exp;
	exp.is_3D = false;
	exp.is_tomo = false;

	// The same file once relative and once absolute: both resolve to the same
	// canonical path and share one cache entry.
	const std::string names[2] = {"1@" + stack_rel, "2@" + tmp.path + "/" + stack_rel};
	for (int i = 0; i < 2; i++)
	{
		ExpParticle particle;
		particle.id = i;
		particle.name = names[i];
		particle.optics_group = 0;
		particle.group_id = 0;
		particle.optics_group_id = i;
		exp.particles.push_back(particle);
		exp.sorted_idx.push_back(i);
	}

	prepare(exp, scratch, "testcache", opts);

	REQUIRE(exp.nr_on_scratch == 2);
	REQUIRE(countCacheFiles(scratch, "testcache") == 1);

	const std::string canonical = std::filesystem::canonical(tmp.path + "/" + stack_rel).string();
	const std::string fn = cachedFile(exp, 0);
	REQUIRE(fn == scratch + "/relion_volatile/testcache/_absolute" + canonical);
	REQUIRE(cachedFile(exp, 1) == fn);
	REQUIRE(cachedImage(exp, 0) == "1@" + fn);
	REQUIRE(cachedImage(exp, 1) == "2@" + fn);
	REQUIRE(sameBytes(wholeFile(fn), wholeFile(tmp.path + "/" + stack_rel)));
}

TEST_CASE("cache refreshes a stack whose source changed", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack = tmp.path + "/stack.mrcs";

	std::vector<float> data(1 * 4 * 4);
	for (size_t i = 0; i < data.size(); i++)
		data[i] = (float) i;
	writeFloatStack(stack, 4, 4, 1, data);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	std::string first_path;
	{
		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack, 1);
		prepare(exp, scratch, "testcache", opts);
		REQUIRE(exp.nr_on_scratch == 1);
		first_path = cachedFile(exp, 0);
	}

	struct stat st_before;
	REQUIRE(stat(stack.c_str(), &st_before) == 0);

	// Rewrite the stack in place with the same size but an older mtime. The
	// size+mtime quick check must then refresh the mirrored file.
	std::vector<float> new_data(1 * 4 * 4, 42.0f);
	writeFloatStack(stack, 4, 4, 1, new_data);
	setMtime(stack, ((long int) st_before.st_mtim.tv_sec - 60) * 1000000000L
	              + (long int) st_before.st_mtim.tv_nsec);

	{
		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack, 1);
		prepare(exp, scratch, "testcache", opts);
		REQUIRE(exp.nr_on_scratch == 1);

		// The mirrored path is stable; the contents are refreshed in place.
		const std::string second_path = cachedFile(exp, 0);
		REQUIRE(second_path == first_path);
		REQUIRE(sameBytes(wholeFile(second_path), wholeFile(stack)));
	}
}

TEST_CASE("cache repairs a truncated stack", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack = tmp.path + "/stack.mrcs";

	std::vector<float> data(2 * 4 * 4);
	for (size_t i = 0; i < data.size(); i++)
		data[i] = (float) i + 1.0f;
	writeFloatStack(stack, 4, 4, 2, data);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	std::string path;
	{
		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack, 2);
		prepare(exp, scratch, "testcache", opts);
		REQUIRE(exp.nr_on_scratch == 2);
		path = cachedFile(exp, 0);
	}

	// A short cached file fails the size check and is copied again.
	std::filesystem::resize_file(path, std::filesystem::file_size(path) - 16);

	Experiment exp;
	exp.is_3D = false;
	exp.is_tomo = false;
	addSliceParticles(exp, stack, 2);
	prepare(exp, scratch, "testcache", opts);

	REQUIRE(exp.nr_on_scratch == 2);
	REQUIRE(sameBytes(wholeFile(cachedFile(exp, 0)), wholeFile(stack)));
}

TEST_CASE("scratch cache copies whole 3D files", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string volume = tmp.path + "/volume.mrc";

	std::vector<float> data(4 * 4 * 3);
	for (size_t i = 0; i < data.size(); i++)
		data[i] = (float) i * 2.0f;
	writeFloatStack(volume, 4, 4, 3, data);

	Experiment exp;
	exp.is_3D = true;
	exp.is_tomo = false;

	ExpParticle particle;
	particle.id = 0;
	particle.name = volume;
	particle.optics_group = 0;
	particle.group_id = 0;
	particle.optics_group_id = 0;
	exp.particles.push_back(particle);
	exp.sorted_idx.push_back(0);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;
	prepare(exp, scratch, "testcache", opts);

	REQUIRE(exp.nr_on_scratch == 1);
	const std::string fn = cachedFile(exp, 0);
	REQUIRE(cachedImage(exp, 0) == fn); // no "@<imgno>" for whole files
	REQUIRE(fn.size() > 4);
	REQUIRE(fn.substr(fn.size() - 4) == ".mrc");
	REQUIRE(std::filesystem::file_size(fn) == 1024 + data.size() * sizeof(float));
	REQUIRE(sameBytes(wholeFile(fn), wholeFile(volume)));
}

TEST_CASE("scratch caches whole tilt-series files", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack = tmp.path + "/tiltseries.mrcs";

	std::vector<float> data(3 * 4 * 4, 5.0f);
	writeFloatStack(stack, 4, 4, 3, data);

	Experiment exp;
	exp.is_3D = false;
	exp.is_tomo = true; // a tilt series is read as one whole stack

	ExpParticle particle;
	particle.id = 0;
	particle.name = stack;
	particle.optics_group = 0;
	particle.group_id = 0;
	particle.optics_group_id = 0;
	exp.particles.push_back(particle);
	exp.sorted_idx.push_back(0);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;
	prepare(exp, scratch, "testcache", opts);

	REQUIRE(exp.nr_on_scratch == 1);
	const std::string fn = cachedFile(exp, 0);
	REQUIRE(cachedImage(exp, 0) == fn); // whole-file entry, no "@<imgno>"
	REQUIRE(fn.size() > 5);
	REQUIRE(fn.substr(fn.size() - 5) == ".mrcs");
	REQUIRE(sameBytes(wholeFile(fn), wholeFile(stack)));
}

TEST_CASE("scratch LRU removes old stacks when space is short", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack_a = tmp.path + "/a.mrcs";
	const std::string stack_b = tmp.path + "/b.mrcs";

	std::vector<float> data_a(2 * 4 * 4, 1.0f);
	std::vector<float> data_b(2 * 4 * 4, 2.0f);
	writeFloatStack(stack_a, 4, 4, 2, data_a);
	writeFloatStack(stack_b, 4, 4, 2, data_b);

	std::string old_path;
	{
		TestCacheOptions opts;
		opts.keep_free_Gb = 0;

		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack_a, 2);
		prepare(exp, scratch, "testcache", opts);
		REQUIRE(exp.nr_on_scratch == 2);
		old_path = cachedFile(exp, 0);
	}

	// Make the old stack look old, so LRU is allowed to remove it.
	const long int old_ns = (long int) time(NULL) * 1000000000L - 3600L * 1000000000L;
	setAtime(old_path, old_ns);

	// Leave just under enough space for stack_b, so removing stack_a is
	// required for the sync to fit.
	const long int free_now = freeBytes(scratch + "/relion_volatile");
	const long int need = (long int) std::filesystem::file_size(stack_b);
	const long int margin = 512;
	long int keep = free_now - need + margin;
	if (keep < 0)
		keep = 0;

	TestCacheOptions tight;
	tight.keep_free_Gb = (double) keep / (1024.0 * 1024 * 1024);

	Experiment exp;
	exp.is_3D = false;
	exp.is_tomo = false;
	addSliceParticles(exp, stack_b, 2);
	prepare(exp, scratch, "testcache", tight);

	REQUIRE_FALSE(std::filesystem::exists(old_path));
	REQUIRE(std::filesystem::exists(cachedFile(exp, 0)));
	REQUIRE(exp.nr_on_scratch == 2);
}

TEST_CASE("old stacks are kept while there is space", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack_a = tmp.path + "/a.mrcs";
	const std::string stack_b = tmp.path + "/b.mrcs";

	std::vector<float> data_a(2 * 4 * 4, 1.0f);
	std::vector<float> data_b(1 * 4 * 4, 2.0f);
	writeFloatStack(stack_a, 4, 4, 2, data_a);
	writeFloatStack(stack_b, 4, 4, 1, data_b);

	std::string old_path;
	{
		TestCacheOptions opts;
		opts.keep_free_Gb = 0;
		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack_a, 2);
		prepare(exp, scratch, "testcache", opts);
		REQUIRE(exp.nr_on_scratch == 2);
		old_path = cachedFile(exp, 0);
	}

	// Very old atime, but plenty of space: nothing may be deleted.
	const long int old_ns = (long int) time(NULL) * 1000000000L - 2L * 3600L * 1000000000L;
	setAtime(old_path, old_ns);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	Experiment exp;
	exp.is_3D = false;
	exp.is_tomo = false;
	addSliceParticles(exp, stack_b, 1);
	prepare(exp, scratch, "testcache", opts);

	REQUIRE(std::filesystem::exists(old_path));
	REQUIRE(exp.nr_on_scratch == 1);
	REQUIRE(std::filesystem::exists(cachedFile(exp, 0)));
}

TEST_CASE("concurrent jobs fill the cache without waiting", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack = tmp.path + "/stack.mrcs";

	std::vector<float> data(6 * 4 * 4);
	for (size_t i = 0; i < data.size(); i++)
		data[i] = (float) i;
	writeFloatStack(stack, 4, 4, 6, data);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	Experiment exp1;
	Experiment exp2;
	exp1.is_3D = exp2.is_3D = false;
	exp1.is_tomo = exp2.is_tomo = false;
	addSliceParticles(exp1, stack, 6);
	addSliceParticles(exp2, stack, 6);

	// Both jobs run at the same time; neither may block on the other.
	std::thread first([&]() { prepare(exp1, scratch, "testcache", opts); });
	std::thread second([&]() { prepare(exp2, scratch, "testcache", opts); });
	first.join();
	second.join();

	// Both jobs copy the same stack concurrently; each publishes through its
	// own temporary file, so both end up with a valid cache.
	REQUIRE(exp1.nr_on_scratch + exp2.nr_on_scratch >= 6);
	REQUIRE(countCacheFiles(scratch, "testcache") == 1);

	// A later job finds the complete cache.
	Experiment exp3;
	exp3.is_3D = false;
	exp3.is_tomo = false;
	addSliceParticles(exp3, stack, 6);
	prepare(exp3, scratch, "testcache", opts);
	REQUIRE(exp3.nr_on_scratch == 6);
	REQUIRE(sameBytes(wholeFile(cachedFile(exp3, 0)), wholeFile(stack)));
}

TEST_CASE("3D CTF volumes are cached per particle", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string vol0 = tmp.path + "/vol0.mrc";
	const std::string vol1 = tmp.path + "/vol1.mrc";
	const std::string ctf0 = tmp.path + "/ctf0.mrc";
	const std::string ctf1 = tmp.path + "/ctf1.mrc";

	std::vector<float> d0(4 * 4 * 3, 1.0f);
	std::vector<float> d1(4 * 4 * 3, 2.0f);
	std::vector<float> c0(4 * 4 * 3, -1.0f);
	std::vector<float> c1(4 * 4 * 3, -2.0f);
	writeFloatStack(vol0, 4, 4, 3, d0);
	writeFloatStack(vol1, 4, 4, 3, d1);
	writeFloatStack(ctf0, 4, 4, 3, c0);
	writeFloatStack(ctf1, 4, 4, 3, c1);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	Experiment exp;
	exp.is_3D = true;
	exp.is_tomo = false;

	for (int i = 0; i < 2; i++)
	{
		ExpParticle particle;
		particle.id = i;
		particle.name = (i == 0) ? vol0 : vol1;
		particle.optics_group = 0;
		particle.group_id = 0;
		particle.optics_group_id = i;
		exp.particles.push_back(particle);
		exp.sorted_idx.push_back(i);
	}
	exp.MDimg.addObject();
	exp.MDimg.setValue(EMDL_CTF_IMAGE, ctf0, 0);
	exp.MDimg.addObject();
	exp.MDimg.setValue(EMDL_CTF_IMAGE, ctf1, 1);

	prepare(exp, scratch, "testcache", opts, true);

	REQUIRE(exp.nr_on_scratch == 2);
	REQUIRE(countCacheFiles(scratch, "testcache") == 4); // two volumes + two CTFs

	REQUIRE(cachedFile(exp, 0) != cachedFile(exp, 1));
	REQUIRE(cachedCtf(exp, 0) != cachedCtf(exp, 1));
	REQUIRE(sameBytes(wholeFile(cachedFile(exp, 0)), wholeFile(vol0)));
	REQUIRE(sameBytes(wholeFile(cachedFile(exp, 1)), wholeFile(vol1)));
	REQUIRE(sameBytes(wholeFile(cachedCtf(exp, 0)), wholeFile(ctf0)));
	REQUIRE(sameBytes(wholeFile(cachedCtf(exp, 1)), wholeFile(ctf1)));

	// Change only the CTF volume of particle 0: it must be re-cached for
	// particle 0 and the particle volumes must stay as they are.
	std::vector<float> c0_new(4 * 4 * 3, -3.0f);
	writeFloatStack(ctf0, 4, 4, 3, c0_new);

	Experiment exp2;
	exp2.is_3D = true;
	exp2.is_tomo = false;
	for (int i = 0; i < 2; i++)
	{
		ExpParticle particle;
		particle.id = i;
		particle.name = (i == 0) ? vol0 : vol1;
		particle.optics_group = 0;
		particle.group_id = 0;
		particle.optics_group_id = i;
		exp2.particles.push_back(particle);
		exp2.sorted_idx.push_back(i);
	}
	exp2.MDimg.addObject();
	exp2.MDimg.setValue(EMDL_CTF_IMAGE, ctf0, 0);
	exp2.MDimg.addObject();
	exp2.MDimg.setValue(EMDL_CTF_IMAGE, ctf1, 1);

	prepare(exp2, scratch, "testcache", opts, true);

	REQUIRE(exp2.nr_on_scratch == 2);
	REQUIRE(cachedFile(exp2, 0) == cachedFile(exp, 0)); // particle 0 hit
	REQUIRE(cachedFile(exp2, 1) == cachedFile(exp, 1)); // particle 1 hit
	REQUIRE(cachedCtf(exp2, 0) == cachedCtf(exp, 0));   // same path, refreshed
	REQUIRE(sameBytes(wholeFile(cachedCtf(exp2, 0)), wholeFile(ctf0)));
}

TEST_CASE("CTF volumes are not fetched when CTF correction is off", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string volume = tmp.path + "/volume.mrc";
	const std::string ctf = tmp.path + "/ctf.mrc";

	std::vector<float> data(4 * 4 * 3, 1.0f);
	writeFloatStack(volume, 4, 4, 3, data);
	writeFloatStack(ctf, 4, 4, 3, data);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	Experiment exp;
	exp.is_3D = true;
	exp.is_tomo = false;

	ExpParticle particle;
	particle.id = 0;
	particle.name = volume;
	particle.optics_group = 0;
	particle.group_id = 0;
	particle.optics_group_id = 0;
	exp.particles.push_back(particle);
	exp.sorted_idx.push_back(0);
	exp.MDimg.addObject();
	exp.MDimg.setValue(EMDL_CTF_IMAGE, ctf, 0);

	prepare(exp, scratch, "testcache", opts); // do_ctf_image = false

	REQUIRE(exp.nr_on_scratch == 1);
	REQUIRE(countCacheFiles(scratch, "testcache") == 1); // only the particle volume
	FileName fn;
	REQUIRE_FALSE(exp.getImageNameOnScratch(0, fn, true));
}

TEST_CASE("LRU leaves stacks of a running job alone", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack_a = tmp.path + "/a.mrcs";
	const std::string stack_b = tmp.path + "/b.mrcs";

	std::vector<float> data_a(2 * 4 * 4, 1.0f);
	std::vector<float> data_b(2 * 4 * 4, 2.0f);
	writeFloatStack(stack_a, 4, 4, 2, data_a);
	writeFloatStack(stack_b, 4, 4, 2, data_b);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	// This job stays alive, so its lease protects stack_a.
	Experiment live;
	live.is_3D = false;
	live.is_tomo = false;
	addSliceParticles(live, stack_a, 2);
	prepare(live, scratch, "testcache", opts);
	REQUIRE(live.nr_on_scratch == 2);
	const std::string a_path = cachedFile(live, 0);

	// Make the second job's stack not fit unless stack_a is deleted.
	const long int free_now = freeBytes(scratch + "/relion_volatile");
	const long int need = (long int) std::filesystem::file_size(stack_b);
	const long int margin = 512;
	long int keep = free_now - need + margin;
	if (keep < 0)
		keep = 0;

	TestCacheOptions tight;
	tight.keep_free_Gb = (double) keep / (1024.0 * 1024 * 1024);

	Experiment second;
	second.is_3D = false;
	second.is_tomo = false;
	addSliceParticles(second, stack_b, 2);
	prepare(second, scratch, "testcache", tight);

	// stack_a is in use by a live job, so it must not be removed, and the
	// second job simply reads from its source.
	REQUIRE(std::filesystem::exists(a_path));
	REQUIRE(second.nr_on_scratch == 0);
	REQUIRE(cachedFile(live, 0) == a_path);
}

TEST_CASE("a live claim is skipped and a stale claim is stolen", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack = tmp.path + "/stack.mrcs";

	std::vector<float> data(1 * 4 * 4, 3.0f);
	writeFloatStack(stack, 4, 4, 1, data);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;

	// Cache the stack once to learn its path, then remove it again.
	std::string path;
	{
		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack, 1);
		prepare(exp, scratch, "testcache", opts);
		REQUIRE(exp.nr_on_scratch == 1);
		path = cachedFile(exp, 0);
	}
	REQUIRE(std::filesystem::remove(path));

	const std::string claim = path + ".tmp";
	{
		std::ofstream out(claim, std::ios::binary | std::ios::trunc);
		out << "claimed";
	}

	// A live claim: another job is copying this stack. Skip it and read from
	// the source; the claim is left untouched.
	{
		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack, 1);
		prepare(exp, scratch, "testcache", opts);
		REQUIRE(exp.nr_on_scratch == 0);
		REQUIRE_FALSE(std::filesystem::exists(path));
		REQUIRE(std::filesystem::exists(claim));
	}

	// A stale claim belongs to a job that died: take it over and copy.
	setMtime(claim, (long int) time(NULL) * 1000000000L - 3600L * 1000000000L);
	{
		Experiment exp;
		exp.is_3D = false;
		exp.is_tomo = false;
		addSliceParticles(exp, stack, 1);
		prepare(exp, scratch, "testcache", opts);
		REQUIRE(exp.nr_on_scratch == 1);
		REQUIRE(std::filesystem::exists(path));
		REQUIRE_FALSE(std::filesystem::exists(claim));
		REQUIRE(sameBytes(wholeFile(path), wholeFile(stack)));
	}
}

TEST_CASE("format suffixes share one cache entry", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack = tmp.path + "/stack.mrcs";

	std::vector<float> data(2 * 4 * 4, 4.0f);
	writeFloatStack(stack, 4, 4, 2, data);

	Experiment exp;
	exp.is_3D = false;
	exp.is_tomo = false;

	// The same file named with and without an explicit format specifier.
	const char *names[2] = {"1@", "2@"};
	for (int i = 0; i < 2; i++)
	{
		ExpParticle particle;
		particle.id = i;
		particle.name = std::string(names[i]) + stack + (i == 0 ? "" : ":mrcs");
		particle.optics_group = 0;
		particle.group_id = 0;
		particle.optics_group_id = i;
		exp.particles.push_back(particle);
		exp.sorted_idx.push_back(i);
	}

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;
	prepare(exp, scratch, "testcache", opts);

	REQUIRE(exp.nr_on_scratch == 2);
	REQUIRE(countCacheFiles(scratch, "testcache") == 1);
	REQUIRE(cachedFile(exp, 0) == cachedFile(exp, 1));
	REQUIRE(cachedImage(exp, 0) == "1@" + cachedFile(exp, 0));
	REQUIRE(cachedImage(exp, 1) == "2@" + cachedFile(exp, 0));
	REQUIRE(sameBytes(wholeFile(cachedFile(exp, 0)), wholeFile(stack)));
}

TEST_CASE("relative paths with .. are resolved before mirroring", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string stack = tmp.path + "/stack.mrcs";

	std::vector<float> data(1 * 4 * 4, 6.0f);
	writeFloatStack(stack, 4, 4, 1, data);
	std::filesystem::create_directories(tmp.path + "/sub");
	CwdGuard cwd(tmp.path + "/sub");

	Experiment exp;
	exp.is_3D = false;
	exp.is_tomo = false;

	ExpParticle particle;
	particle.id = 0;
	particle.name = "../stack.mrcs";
	particle.optics_group = 0;
	particle.group_id = 0;
	particle.optics_group_id = 0;
	exp.particles.push_back(particle);
	exp.sorted_idx.push_back(0);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;
	prepare(exp, scratch, "testcache", opts);

	// The mirror uses the canonical absolute path, so ".." cannot alias two
	// different files and the cache path is independent of the working dir.
	REQUIRE(exp.nr_on_scratch == 1);
	REQUIRE(countCacheFiles(scratch, "testcache") == 1);
	const std::string canonical = std::filesystem::canonical(stack).string();
	const std::string fn = cachedFile(exp, 0);
	REQUIRE(fn == scratch + "/relion_volatile/testcache/_absolute" + canonical);
	REQUIRE(cachedImage(exp, 0) == "1@" + fn);
	REQUIRE(sameBytes(wholeFile(fn), wholeFile(stack)));
}

TEST_CASE("CTF volumes named as slices keep their slice number", "[scratch]")
{
	TempDir tmp;
	const std::string scratch = tmp.path + "/scratch";
	const std::string vol0 = tmp.path + "/vol0.mrc";
	const std::string vol1 = tmp.path + "/vol1.mrc";
	const std::string ctf_stack = tmp.path + "/ctfstack.mrc";

	std::vector<float> d0(4 * 4 * 3, 1.0f);
	std::vector<float> d1(4 * 4 * 3, 2.0f);
	std::vector<float> c0(4 * 4 * 3, -1.0f);
	std::vector<float> c1(4 * 4 * 3, -2.0f);
	std::vector<float> ctf_data(c0);
	ctf_data.insert(ctf_data.end(), c1.begin(), c1.end());
	writeFloatStack(vol0, 4, 4, 3, d0);
	writeFloatStack(vol1, 4, 4, 3, d1);
	writeFloatStack(ctf_stack, 4, 4, 6, ctf_data); // two 3D volumes in one file

	Experiment exp;
	exp.is_3D = true;
	exp.is_tomo = false;

	for (int i = 0; i < 2; i++)
	{
		ExpParticle particle;
		particle.id = i;
		particle.name = (i == 0) ? vol0 : vol1;
		particle.optics_group = 0;
		particle.group_id = 0;
		particle.optics_group_id = i;
		exp.particles.push_back(particle);
		exp.sorted_idx.push_back(i);
	}
	exp.MDimg.addObject();
	exp.MDimg.setValue(EMDL_CTF_IMAGE, "1@" + ctf_stack, 0);
	exp.MDimg.addObject();
	exp.MDimg.setValue(EMDL_CTF_IMAGE, "2@" + ctf_stack, 1);

	TestCacheOptions opts;
	opts.keep_free_Gb = 0;
	prepare(exp, scratch, "testcache", opts, true);

	REQUIRE(exp.nr_on_scratch == 2);
	REQUIRE(countCacheFiles(scratch, "testcache") == 3); // two volumes + one CTF stack

	const std::string ctf_path = cachedFile(cachedCtf(exp, 0));
	REQUIRE(cachedFile(cachedCtf(exp, 1)) == ctf_path);
	REQUIRE(cachedCtf(exp, 0) == "1@" + ctf_path);
	REQUIRE(cachedCtf(exp, 1) == "2@" + ctf_path);
	REQUIRE(sameBytes(wholeFile(ctf_path), wholeFile(ctf_stack)));
}
