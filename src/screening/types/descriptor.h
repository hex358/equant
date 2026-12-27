// ============================================================================
// Harmonic Descriptor and SGP4 Initialization Types
// ============================================================================

// RawInit carries the common-epoch SGP4 state into K0. HarmonicDescriptor and its host/device
// SoA forms carry the resulting analytic representation through the screening stages.
#pragma once

#include <cstdint>
#include <cmath>
#include <vector>

#include "constants.h"
#include "config.h"

namespace screening {

// ============================================================================
// RawInit - SGP4 Epoch State and Secular Rates (TEME)
// ============================================================================
// Orbital elements and perturbation rates extracted from SGP4 propagation contexts
// at the common reference epoch. Serves as the initialization interface into the
// harmonic model. Angles are stored in radians, rates in radians per minute.
struct RawInit {
    KilometersF semi_major_axis_km;                  // Semi-major axis in kilometers (satrec.a * R_EARTH_KM)
    double eccentricity;                             // Orbital eccentricity
    double cos_inclination, sin_inclination;         // Trigonometric factors of inclination (cos i, sin i)
    double mean_anomaly_rate_rad_per_min;            // Mean anomaly rate (rad/min)
    double argument_of_perigee_rate_rad_per_min;     // Argument of perigee rate (rad/min)
    double raan_rate_rad_per_min;                    // Right ascension of ascending node rate (rad/min)
    double unkozai_mean_motion_rad_per_min;          // Un-Kozai mean motion (rad/min), scaling drag rates
    RadiansD mean_anomaly_at_common_epoch_radians;       // Mean anomaly at common epoch t0 (rad)
    RadiansD argument_of_perigee_at_common_epoch_radians;// Argument of perigee at common epoch t0 (rad)
    RadiansD raan_at_common_epoch_radians;               // RAAN at common epoch t0 (rad)
    double sgp4_tempa_linear_coefficient_per_min;        // Linear scale factor for semi-major axis decay
    double sgp4_phase_quadratic_coefficient_per_min2;    // Quadratic phase drag coefficient (t2cof)
    double sgp4_phase_cubic_coefficient_per_min3;        // Cubic phase drag coefficient (t3cof)
    double sgp4_phase_quartic_coefficient_per_min4;      // Quartic phase drag coefficient (t4cof)
    double sgp4_phase_quintic_coefficient_per_min5;      // Quintic phase drag coefficient (t5cof)
    double sgp4_tempa_quadratic_coefficient_per_min2;    // Quadratic semi-major axis decay coefficient (d2)
    double sgp4_tempa_cubic_coefficient_per_min3;        // Cubic semi-major axis decay coefficient (d3)
    double sgp4_tempa_quartic_coefficient_per_min4;      // Quartic semi-major axis decay coefficient (d4)
    int    uses_simplified_drag_model;                   // Flag indicating SGP4 simplified drag formulation (isimp == 1)
    double minutes_from_tle_epoch_to_common_epoch;       // Time offset (minutes) from TLE epoch to common epoch t0
    double inclination_rate_rad_per_min;                 // Deep-space secular inclination rate (rad/min)
    double raan_quadratic_coefficient_rad_per_min2;      // Quadratic nodal acceleration coefficient (nodecf, rad/min^2)
    double eccentricity_excursion_bound;                 // Maximum eccentricity excursion across horizon
    RadiansD inclination_excursion_bound_radians;        // Separate inclination channel; plane excursion is carried jointly
    RadiansD lunar_solar_unmodeled_along_track_angle_radians; // Lunar-solar along-track excursion the cubic fit does not cover (rad)
    RadiansD resonance_along_track_allowance_radians;    // Resonant libration along-track chord allowance (rad)
    double lunar_solar_phase_linear_coefficient;         // Linear coefficient for lunar-solar phase correction
    double lunar_solar_phase_quadratic_coefficient;      // Quadratic coefficient for lunar-solar phase correction
    double lunar_solar_phase_cubic_coefficient;          // Cubic coefficient for lunar-solar phase correction
    RadiansD midpoint_osculating_inclination_radians;    // Osculating inclination at horizon midpoint H/2 (rad)
    RadiansD osculating_raan_at_common_epoch_radians;    // Osculating RAAN at common epoch t0 (rad)
    RadiansD osculating_argument_of_latitude_at_common_epoch_radians; // Osculating argument of latitude at t0 (rad)
    RadiansD plane_excursion_bound_radians;              // Maximum orbital plane wobble excursion bound (rad)
    double tle_epoch_julian_date, tle_epoch_julian_fraction; // TLE epoch Julian Date and fractional part
    int    norad_catalogue_id;                           // NORAD satellite catalogue identifier
    char   sgp4_method;                                  // SGP4 deep space ('d') or near-earth ('n') method flag
    int    initialization_status;                        // SGP4 initialization status code (0 = success)
};

// ============================================================================
// DescriptorClass - Harmonic Count Buckets
// ============================================================================
// Classification buckets for near-earth objects based on retained harmonic count K.
// Objects requiring K > K_MAX or marked deep-space / high-eccentricity are routed.
// The bucket values are the retained count itself, so raising K_MAX needs one more here.
enum class DescriptorClass : uint8_t { BUCKET1 = 1, BUCKET2 = 2, BUCKET3 = 3, BUCKET4 = 4, ROUTE = 255 };

// ============================================================================
// HarmonicDescriptor - Analytic Harmonic Representation
// ============================================================================
// Expands the in-plane trajectory into analytical cosine and sine Fourier coefficients.
// Frequencies are carried in FP64, amplitudes in FP32.
struct HarmonicDescriptor {
    // Secular rates and polynomial phase coefficients (FP64)
    double arg_latitude_rate;          // Mean argument of latitude rate omega_u = M_dot + omega_dot (rad/min)
    double nodal_precession_rate;      // Nodal precession rate Omega_dot (rad/min)
    double mean_anomaly_rate_rad_per_min; // Mean anomaly rate M_dot (rad/min)
    double mean_anomaly_acceleration_rad_per_min2; // Quadratic phase drag acceleration M_ddot (rad/min^2)
    double inclination_rate_rad_per_min; // Linear inclination rate for deep-space orbits (rad/min)
    double raan_quadratic_coefficient_rad_per_min2; // Quadratic nodal drift coefficient (rad/min^2)
    double mean_anomaly_cubic_coefficient_rad_per_min3; // Endpoint-preserving cubic drag coefficient (rad/min^3)
    double mean_anomaly_quartic_coefficient_rad_per_min4; // Endpoint-preserving quartic drag coefficient (rad/min^4)
    double mean_anomaly_quintic_coefficient_rad_per_min5; // Endpoint-preserving quintic drag coefficient (rad/min^5)
    RadiansD initial_mean_anomaly, initial_arg_perigee, initial_raan; // Initial angles at common epoch t0 (rad)

    // Orbital geometry and residual bounding radii (FP32)
    KilometersF effective_semi_major_axis_km; // Effective semi-major axis a_eff including secular J2 shifts (km)
    // Scale the dominant harmonic into prograde, retrograde and cross-track amplitudes. The
    // first two are 0.5*(1 + cos i) and 0.5*(1 - cos i), so their difference recovers cos i
    // without a separate field or a trig call.
    float prograde_inclination_factor, retrograde_inclination_factor, sin_inclination;
    float effective_eccentricity;              // Effective eccentricity e_eff
    KilometersF out_of_plane_amplitude_km;     // Amplitude of the cross-track 1u harmonic displacement (km)
    KilometersF k1_k2_residual_radius_km;      // Conservative bounding residual radius delta for K1/K2 screening (km)
    KilometersF k3_residual_radius_km;         // Refined residual radius delta_3 for K3 confirmation (km)
    uint8_t retained_harmonic_count;           // Number of active oscillating harmonics K <= K_MAX

    // Analytic Fourier coefficients for in-plane coordinates (FP32, k = 0..K_MAX)
    float  Xre[N_HARM], Xim[N_HARM];           // Real and imaginary Fourier coefficients for x_p(M)
    float  Yre[N_HARM], Yim[N_HARM];           // Real and imaginary Fourier coefficients for y_p(M)
};

// ============================================================================
// HostDescriptorArrays - Host Structure-of-Arrays (SoA)
// ============================================================================
// One contiguous array per descriptor field. A whole field therefore transfers as a single
// copy, and host-side passes over one field walk memory linearly.
//
// copy_host_desc mirrors the device table only when host retention is requested; otherwise only
// n and norad_catalogue_ids are populated. The screening path remains device-resident, while the
// host mirror supplies descriptor values used by diagnostic reductions.
//
// The quartic and quintic drag coefficients remain device-only because no host-side calculation
// consumes those planes.
struct HostDescriptorArrays {
    int n = 0;
    std::vector<double> arg_latitude_rate, nodal_precession_rate, mean_anomaly_rate_rad_per_min;
    std::vector<double> mean_anomaly_acceleration_rad_per_min2, mean_anomaly_cubic_coefficient_rad_per_min3;
    std::vector<double> inclination_rate_rad_per_min, raan_quadratic_coefficient_rad_per_min2;
    std::vector<RadiansD> initial_mean_anomaly, initial_arg_perigee, initial_raan;
    std::vector<KilometersF> effective_semi_major_axis_km, out_of_plane_amplitude_km;
    std::vector<KilometersF> k1_k2_residual_radius_km, k3_residual_radius_km;
    std::vector<float> prograde_inclination_factor, retrograde_inclination_factor, sin_inclination, effective_eccentricity;
    std::vector<uint8_t> retained_harmonic_count;
    // Harmonic-major layout: size n * N_HARM, indexed [k * n + i]
    std::vector<float>  Xre, Yre, Xim, Yim;
    std::vector<int>    norad_catalogue_ids;
};

// ============================================================================
// DeviceDescriptorArrays - Device Structure-of-Arrays (SoA, TEME)
// ============================================================================
// Batched orbital descriptors laid out in contiguous device memory.
struct DeviceDescriptorArrays {
    int n = 0;
    // Single contiguous device arena backing all SoA member planes with 256-byte alignment.
    void   *arena = nullptr;
    double *arg_latitude_rate = nullptr;
    double *nodal_precession_rate = nullptr;
    double *mean_anomaly_rate_rad_per_min = nullptr;
    double *mean_anomaly_acceleration_rad_per_min2 = nullptr;
    double *mean_anomaly_cubic_coefficient_rad_per_min3 = nullptr;
    double *mean_anomaly_quartic_coefficient_rad_per_min4 = nullptr;
    double *mean_anomaly_quintic_coefficient_rad_per_min5 = nullptr;
    double *inclination_rate_rad_per_min = nullptr;
    double *raan_quadratic_coefficient_rad_per_min2 = nullptr;
    RadiansD *initial_mean_anomaly = nullptr;
    RadiansD *initial_arg_perigee = nullptr;
    RadiansD *initial_raan = nullptr;
    KilometersF *effective_semi_major_axis_km = nullptr;
    KilometersF *out_of_plane_amplitude_km = nullptr;
    KilometersF *k1_k2_residual_radius_km = nullptr;
    KilometersF *k3_residual_radius_km = nullptr;
    float *prograde_inclination_factor = nullptr;
    float *retrograde_inclination_factor = nullptr;
    float *sin_inclination = nullptr;
    float *effective_eccentricity = nullptr;
    uint8_t *retained_harmonic_count = nullptr;
    // Four harmonic-major planes of n * N_HARM elements each, indexed [k * n + i]
    float  *Xre = nullptr;
    float  *Xim = nullptr;
    float  *Yre = nullptr;
    float  *Yim = nullptr;
    int    *norad_catalogue_ids = nullptr;
    // Per-bucket local object index lists for K in 1..K_MAX
    int    *bucket_ids[K_MAX + 1] = {nullptr};
    int     bucket_count[K_MAX + 1] = {0};
    // Objects routed out of harmonic screening, named by catalogue ID. Every pair involving one
    // of these is treated as a candidate over the whole horizon rather than screened.
    int    *routed_norad_catalogue_ids = nullptr;
    int     route_count = 0;
};

// ============================================================================
// Descriptor Construction and Transfer Functions
// ============================================================================
// Constructs device SoA descriptor tables from raw initializations.
void build_device_soa(int object_count, const RawInit* host_initializations,
                      const K0Config& config, DeviceDescriptorArrays& device_descriptors,
                      HostDescriptorArrays& host_descriptors,
                      std::vector<int> bucket_object_indices[K_MAX + 1],
                      std::vector<int>& routed_catalogue_ids,
                      bool keep_host_desc = true);

// Copies device descriptor SoA arrays to host memory on demand.
void copy_host_desc(const DeviceDescriptorArrays& device_descriptors,
                    HostDescriptorArrays& host_descriptors);

}  // namespace screening
