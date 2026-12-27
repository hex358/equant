// ============================================================================
// Pipeline Configuration
// ============================================================================

#pragma once

namespace screening {

struct K0Config {
    double screening_radius_km = 5.0;            // Primary conjunction screening radius (km)
    double horizon_minutes = 1440.0;             // Screening time horizon duration (minutes)
    double harmonic_tolerance_km = 5.0;          // Fourier truncation threshold for harmonic bucketing (km)
    double eccentricity_route_threshold = 0.5;   // Eccentricity above which an object is routed
    double residual_route_threshold_km = 25.0;   // Residual bound above which an object is routed (km)
    double sgp4_model_allowance_km = 1.0;        // Flat residual allowance, deep space only (km)
    double common_epoch_julian_date = 0.0;       // Reference epoch t0 (JD); 0 means derive it
};

}  // namespace screening
