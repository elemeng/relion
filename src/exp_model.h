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
#ifndef EXP_MODEL_H_
#define EXP_MODEL_H_
#include <cstdint>
#include <fstream>
#include "src/matrix2d.h"
#include "src/image.h"
#include "src/multidim_array.h"
#include "src/metadata_table.h"
#include "src/time.h"
#include "src/ctf.h"
#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/tomography/tomogram_set.h>
#include <src/jaz/tomography/tomo_ctf_helper.h>
#include <src/jaz/tomography/tomogram.h>
#include <src/jaz/tomography/particle_set.h>

/// Reserve large vectors with some reasonable estimate
// Larger numbers will still be OK, but memory management might suffer
#define MAX_NR_GROUPS 2000
using namespace gravis;

////////////// Scratch-disk cache

////////////// Hierarchical metadata model

class ExpImage
{
public:

	// To which particle does this image belong
	long int particle_id;

    // Projection matrix for tilt series stacks
    Matrix2D<RFLOAT> Aproj;

    // CTF information for defocus adjustment of tilt seriers
    float defU, defV, defAngle, scale, dose, bfactor, phase_shift;

    // Empty Constructor
	ExpImage() {}

	// Destructor needed for work with vectors
	~ExpImage() {}

	// Copy constructor needed for work with vectors
	ExpImage(ExpImage const& copy)
	{
		particle_id = copy.particle_id;
		Aproj = copy.Aproj;
        defU = copy.defU;
        defV = copy.defV;
        defAngle = copy.defAngle;
        scale = copy.scale;
        dose = copy.dose;
        bfactor = copy.bfactor;
        phase_shift = copy.phase_shift;
	}

	// Define assignment operator in terms of the copy constructor
	ExpImage& operator=(ExpImage const& copy)
	{

		particle_id = copy.particle_id;
        Aproj = copy.Aproj;
        defU = copy.defU;
        defV = copy.defV;
        defAngle = copy.defAngle;
        scale = copy.scale;
        dose = copy.dose;
        bfactor = copy.bfactor;
        phase_shift = copy.phase_shift;
		return *this;
	}
};

class ExpParticle
{
public:

    // Position of the image in the original input STAR file
    long int id;

    // Name of this particle (by this name it will be recognised upon reading)
    FileName name;

    // Pre-read array of the image in RAM
    MultidimArray<float> img;

    // Which tomogram does this particle belong to
    int tomogram_id;

    // ID of the group that this particle comes from
    long int group_id;

    // The optics group for this particle
    int optics_group;

    // This is the Nth particle in its optics_group
    long int optics_group_id;

    // Random subset this particle belongs to
	int random_subset;

	// Vector of all the images for this particle
	std::vector<ExpImage> images;

	// Empty Constructor
	ExpParticle() {}

	// Destructor needed for work with vectors
	~ExpParticle() {}

	// Copy constructor needed for work with vectors
	ExpParticle(ExpParticle const& copy)
	{
        id = copy.id;
        name = copy.name;
        img = copy.img;
        tomogram_id = copy.tomogram_id;
        group_id = copy.group_id;
        random_subset = copy.random_subset;
        optics_group = copy.optics_group;
        optics_group_id = copy.optics_group_id;
		images = copy.images;
	}

	// Define assignment operator in terms of the copy constructor
	ExpParticle& operator=(ExpParticle const& copy)
	{
        id = copy.id;
        name = copy.name;
        img = copy.img;
        tomogram_id = copy.tomogram_id;
        group_id = copy.group_id;
        random_subset = copy.random_subset;
        optics_group = copy.optics_group;
        optics_group_id = copy.optics_group_id;
        images = copy.images;
		return *this;
	}

	int numberOfImages()
	{
		return images.size();
	}

};

class ExpGroup
{
public:
	// ID of this group
	long int id;

	// The optics_group for this group
	int optics_group;

	// Name of this group (by this name it will be recognised upon reading)
	std::string name;

	// Empty Constructor
	ExpGroup() {}

	// Destructor needed for work with vectors
	~ExpGroup() {}

	// Copy constructor needed for work with vectors
	ExpGroup(ExpGroup const& copy)
	{
		id = copy.id;
		optics_group = copy.optics_group;
		name = copy.name;
	}

	// Define assignment operator in terms of the copy constructor
	ExpGroup& operator=(ExpGroup const& copy)
	{
		id = copy.id;
		optics_group = copy.optics_group;
		name = copy.name;
		return *this;
	}
};

class Experiment
{
public:
	// All groups in the experiment
	std::vector<ExpGroup> groups;

	// All particles in the experiment
	std::vector<ExpParticle> particles;

	// Indices of the sorted particles
	std::vector<long int> sorted_idx;

	// Number of particles in random subsets 1 and 2;
	long int nr_particles_subset1, nr_particles_subset2;

	// Number of images per optics group
	std::vector<long int> nr_particles_per_optics_group;

	// One large MetaDataTable for all particles
	MetaDataTable MDimg;

    // TODO: Pointer to the relevant MetaDataTable for all particles (MDimg for SPA, particleSet.partTable for STA)
    //MetaDataTable *ptrMDimg;

    // For subtomogram averaging in RELION-4.1....
    ParticleSet particleSet;
    TomogramSet tomogramSet;

    // Number of bodies in multi-body refinement
	int nr_bodies;

	// Vector with MetaDataTables for orientations of different bodies in the multi-body refinement
	std::vector<MetaDataTable> MDbodies;

	// Observation model holding the data for all optics groups
	ObservationModel obsModel;

	// Directory on scratch disk to copy particles to (ends with a slash)
	FileName fn_scratch;

	// Root of the scratch cache, i.e. <scratch_dir>/relion_volatile/
	FileName fn_scratch_root;

	// Per particle: index into scratch_entry_paths of the cached stack, or -1
	// when the particle is read from its original location. The mapping is
	// positional: it relies on particles staying in the order they were read.
	std::vector<int32_t> scratch_entry_of_particle;

	// Per particle: image number within its source stack, used to build
	// "<imgno>@<cached stack>". Zero for whole-file (3D / tilt-series)
	// particles, which are read as a complete file.
	std::vector<int32_t> scratch_imgno_of_particle;

	// Cache path of every source stack, indexed by the values in
	// scratch_entry_of_particle. Empty when the stack is not on scratch.
	std::vector<FileName> scratch_entry_paths;

	// Per particle: index into scratch_entry_paths of its cached CTF volume,
	// or -1. Only used for 3D CTF correction (rlnCtfImage).
	std::vector<int32_t> scratch_ctf_entry_of_particle;

	// Per particle: image number within the cached CTF stack, as for the
	// particle data above. Zero for whole-file CTF volumes.
	std::vector<int32_t> scratch_ctf_imgno_of_particle;

	// Number of particles whose particle data is read from the scratch cache
	long int nr_on_scratch;

	// Lease on this node's cache; -1 when this process does not hold one.
	// A lease protects every cached stack this job may read from LRU cleanup.
	int scratch_lease_fd;
	FileName fn_scratch_lease;
	long int scratch_start_ns;

	// Is this sub-tomograms?
	bool is_tomo, is_3D;

	// Empty Constructor
	Experiment()
	{
		clear();
	}

	// The cache mapping is large and is not meant to be duplicated.
	Experiment(const Experiment &) = delete;
	Experiment &operator=(const Experiment &) = delete;

	~Experiment()
	{
		clear();
	}

	void clear()
	{
		closeScratchCache();
		groups.clear();
		groups.reserve(MAX_NR_GROUPS);
		particles.clear(); // reserve upon reading
        particleSet.clearParticles();
		sorted_idx.clear();
		nr_particles_subset1 = nr_particles_subset2 = 0;
		nr_bodies = 1;
		fn_scratch = "";
		fn_scratch_root = "";
		scratch_entry_of_particle.clear();
		scratch_imgno_of_particle.clear();
		scratch_entry_paths.clear();
		scratch_ctf_entry_of_particle.clear();
		scratch_ctf_imgno_of_particle.clear();
		nr_on_scratch = 0;
		scratch_lease_fd = -1;
		fn_scratch_lease = "";
		scratch_start_ns = 0;
		is_3D = false;
        is_tomo = false;
		MDimg.clear();
		MDimg.setIsList(false);
		MDbodies.clear();
		MDimg.setName("images");
	}

	// Calculate the total number of particles in this experiment
	long int numberOfParticles(int random_subset = 0);

	// Get the total number of images in a given particle
	long int numberOfImagesInParticle(long int part_id);

	// Calculate the total number of groups in this experiment
	long int numberOfGroups();

	// Calculate the total number of optics groups in this experiment
	int numberOfOpticsGroups();

	// Is any of the optics groups CTF-premultiplied?
	bool hasCtfPremultiplied();

    // Is any of the optics groups CTF-premultiplied?
    bool hasCtfCorrected();

	// Get the pixel size for this optics group
	RFLOAT getOpticsPixelSize(int optics_group);

	// Get the original image size for this optics group
	int getOpticsImageSize(int optics_group);

	// Get the random_subset for this particle
	int getRandomSubset(long int part_id);

	// Get the group_id for this particle
	long int getGroupId(long int part_id);

	// Get the optics group to which this particle belongs
	int getOpticsGroup(long int part_id);

	// Get the pixel size for (all) the images of this particle
	RFLOAT getImagePixelSize(long int part_id);

    // Get the rotation matrix for Nth image of the subtomo particle
    Matrix2D<RFLOAT> getRotationMatrix(long int part_id, int img_id);

    // Get the shift in the 2D tilt series image for a subtomo particle from a 3D shift
    void getTranslationInTiltSeries(long int part_id, int img_id,
                                    RFLOAT shift3d_x, RFLOAT shift3d_y, RFLOAT shift3d_z,
                                    RFLOAT &shift2d_x, RFLOAT &shift2d_y, RFLOAT &shift2d_z);

    // Get the vector of number of images per group_id
	void getNumberOfParticlesPerGroup(std::vector<long int> &nr_particles_per_group, int random_subset = 0);

	// Get the vector of number of images per group_id
	void getNumberOfParticlesPerOpticsGroup(std::vector<long int> &nr_particles_per_group, int random_subset = 0);

	// Get the metadata-row for this image in a separate MetaDataTable
	MetaDataTable getMetaDataParticle(long int part_id);

	// Which micrograph (or tomogram) doe this particle image comes from?
	FileName getMicrographName(long int part_id);

	// Add a particle
	void addParticle(std::string img_name, int optics_group, long int group_id, int random_subset = 0, int tomogram_id = 0);

 	// Add an image to the given particle
	void addImageToParticle(long int part_id, d4Matrix *Aproj = NULL, CTF *ctf = NULL, float dose = 0., double BfactorPerElectronDose = 0.);

	// Add a group
	long int addGroup(std::string mic_name, int optics_group);

	// for separate refinement of random halves of the data
	void divideParticlesInRandomHalves(int seed, bool do_helical_refine = false);

	// Randomise the order of the particles
	void randomiseParticlesOrder(int seed, bool do_split_random_halves = false, int subsets_size = -1);

	// Make sure the images inside each particle are in the right order
	void orderImagesInParticles();

	// Add a given number of new bodies (for multi-body refinement) to the Experiment,
	// by copying the relevant entries from MDimg into MDbodies
	void initialiseBodies(int _nr_bodies);

	// Get the image name for a given part_id
	bool getImageNameOnScratch(long int part_id, FileName &fn_img, bool is_ctf_image = false);

	// Work out where this run keeps its particles on the scratch disk. Cheap:
	// it only derives paths, it does not touch the disk.
	void setScratchDirectory(FileName _fn_scratch, FileName _project = "", int verb = 0);

	// Mirror the source stacks that are missing from the cache. Existing
	// stacks are re-used; the least recently used ones are removed only when
	// the new stacks do not fit in the free space. do_ctf_image also caches
	// the per-particle rlnCtfImage volumes (3D CTF correction only).
	void copyParticlesToScratch(int verb, RFLOAT keep_free_Gb, bool do_ctf_image = false);

    // Read from file
	bool read(
		FileName fn_in, FileName fn_tomo, FileName fn_motion,
		bool do_ignore_particle_name = false,
		bool do_ignore_group_name = false, bool do_preread_images = false,
		bool need_tiltpsipriors_for_helical_refine = false,
        bool set_offset_priors_to_offsets = false, int verb = 0);

	// Write
	void write(FileName fn_root, bool remove_offset_priors = false);


private:

	// Take and release the node-cache lease that protects this job's entries
	// from another job's LRU cleanup.
	void openScratchCache();
	void closeScratchCache();

	struct compareOpticsGroupsParticles
	{
	    const std::vector<ExpParticle>& particles;
	    compareOpticsGroupsParticles(const std::vector<ExpParticle>& particles) : particles(particles) { }
	    bool operator()(const long int i, const long int j) { return particles[i].optics_group < particles[j].optics_group;}
	};

	struct compareRandomSubsetParticles
	{
	    const std::vector<ExpParticle>& particles;
	    compareRandomSubsetParticles(const std::vector<ExpParticle>& particles) : particles(particles) { }
	    bool operator()(const long int i, const long int j) { return particles[i].random_subset < particles[j].random_subset;}
	};


};

#endif /* METADATA_MODEL_H_ */
