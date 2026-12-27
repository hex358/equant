// ============================================================================
// SGP4 Adapter Interface
// ============================================================================

#pragma once

#include "../types/descriptor.h"
#include "../../../third_party/vallado/SGP4.h"
#include "catalogue.h"

// ============================================================================
// SGP4 Initialization and Propagation Interfaces
// ============================================================================

// Initializes an SGP4 elsetrec satellite record and RawInit descriptor from
// input TLE parameters using Vallado SGP4 initialization routines.
int initialize_satrec_from_tle(const TleInput& input, elsetrec& satrec,
                               screening::RawInit& output_initialization);

// Propagates a satellite state to a common reference epoch and fits secular
// drift rates and perturbation bounds across the screening horizon.
void propagate_to_common_epoch(elsetrec& satrec, double common_epoch_jd, double horizon_minutes,
                               screening::RawInit& initialization);

// ============================================================================
// dpper Lunar-Solar Perturbation Interfaces
// ============================================================================

// Calculates the instantaneous in-plane along-track angle correction from
// lunar-solar periodic perturbations applied within SGP4 dpper.
double compute_dpper_along_track_angle_correction(const elsetrec& satrec,
                                                   double time_minutes);

// Bounds the deep-space lunar-solar out-of-plane angular excursion over the
// screening horizon, in closed form.
double compute_dpper_plane_excursion_bound(const elsetrec& satrec,
                                           double horizon_minutes);

// Bounds the deep-space lunar-solar along-track angular excursion over the
// screening horizon, in closed form.
double compute_dpper_along_track_excursion_bound(const elsetrec& satrec,
                                                 double horizon_minutes);

// Fits a 4-point cubic polynomial to the lunar-solar along-track perturbation
// curve across the screening horizon.
bool fit_dpper_along_track_angle_cubic(elsetrec& satrec, double base_minutes,
                                       double horizon_minutes, double& linear_coefficient,
                                       double& quadratic_coefficient, double& cubic_coefficient);

// Computes the maximum Lagrange remainder bound for the along-track cubic
// polynomial fit over the screening horizon.
double compute_dpper_along_track_cubic_remainder_bound(const elsetrec& satrec,
                                                       double horizon_minutes);
