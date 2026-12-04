#pragma once

#include "Models.h"

#include <string_view>
#include <vector>

namespace tp
{
	struct PatternPreset
	{
		std::string_view name;
		std::string_view description;
		ModelParams params;
		int warmupSteps = 400;
		double colorMin = 0.0;
		double colorMax = 1.0;
	};

	[[nodiscard]] inline std::vector<PatternPreset> BuildAllPresets()
	{
		return {
			// ---- 1. Gray-Scott (Pearson 1993) ----
			{
				.name = "Gray-Scott: Mitosis (Bacteria)",
				.description = "Self-replicating spots dividing like bacteria (Pearson F=0.0367, k=0.0649).",
				.params = { .kind = ModelKind::GrayScott, .du = 0.16, .dv = 0.08, .p1 = 0.0367, .p2 = 0.0649, .dt = 1.0, .noiseAmplitude = 0.05,
							.seed = SeedKind::MultiPatch, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = true },
				.warmupSteps = 1800,
				.colorMin = 0.0,
				.colorMax = 0.45
			},
			{
				.name = "Gray-Scott: Coral Growth",
				.description = "Branching coral-like labyrinthine fingers (F=0.0545, k=0.062).",
				.params = { .kind = ModelKind::GrayScott, .du = 0.16, .dv = 0.08, .p1 = 0.0545, .p2 = 0.062, .dt = 1.0, .noiseAmplitude = 0.05,
							.seed = SeedKind::CenterPatch, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = true },
				.warmupSteps = 2200,
				.colorMin = 0.0,
				.colorMax = 0.45
			},
			{
				.name = "Gray-Scott: Labyrinth Maze",
				.description = "Dense brain-coral / fingerprint labyrinth (F=0.029, k=0.057).",
				.params = { .kind = ModelKind::GrayScott, .du = 0.16, .dv = 0.08, .p1 = 0.029, .p2 = 0.057, .dt = 1.0, .noiseAmplitude = 0.05,
							.seed = SeedKind::MultiPatch, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = true },
				.warmupSteps = 2000,
				.colorMin = 0.0,
				.colorMax = 0.45
			},
			{
				.name = "Gray-Scott: Worms & Spots",
				.description = "Coexisting worm filaments and spots (F=0.062, k=0.061).",
				.params = { .kind = ModelKind::GrayScott, .du = 0.16, .dv = 0.08, .p1 = 0.062, .p2 = 0.061, .dt = 1.0, .noiseAmplitude = 0.05,
							.seed = SeedKind::MultiPatch, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = true },
				.warmupSteps = 1800,
				.colorMin = 0.0,
				.colorMax = 0.50
			},
			{
				.name = "Gray-Scott: Pulsating Waves (Chaos)",
				.description = "Spatiotemporal chaos with colliding chemical wavefronts (F=0.025, k=0.050).",
				.params = { .kind = ModelKind::GrayScott, .du = 0.16, .dv = 0.08, .p1 = 0.025, .p2 = 0.050, .dt = 1.0, .noiseAmplitude = 0.05,
							.seed = SeedKind::MultiPatch, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = true },
				.warmupSteps = 1200,
				.colorMin = 0.0,
				.colorMax = 0.40
			},

			// ---- 2. Brusselator (Prigogine & Lefever 1968) ----
			{
				.name = "Brusselator: Hexagonal Spots",
				.description = "Classic trimolecular Turing hexagonal spot array (A=4.5, B=7.8).",
				.params = { .kind = ModelKind::Brusselator, .du = 0.8, .dv = 8.0, .p1 = 4.5, .p2 = 7.8, .gamma = 0.4, .dt = 0.04, .noiseAmplitude = 0.1,
							.seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1200,
				.colorMin = 2.0,
				.colorMax = 8.0
			},
			{
				.name = "Brusselator: Turing Stripes",
				.description = "Higher B drives Brusselator from spots into crisp stripes (A=4.5, B=9.2).",
				.params = { .kind = ModelKind::Brusselator, .du = 0.8, .dv = 8.0, .p1 = 4.5, .p2 = 9.2, .gamma = 0.4, .dt = 0.04, .noiseAmplitude = 0.1,
							.seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1200,
				.colorMin = 1.5,
				.colorMax = 9.0
			},

			// ---- 3. Schnakenberg (1979) ----
			{
				.name = "Schnakenberg: Leopard Spots",
				.description = "Glycolysis activator-depleted Turing spots (a=0.1, b=0.9).",
				.params = { .kind = ModelKind::Schnakenberg, .du = 0.08, .dv = 3.2, .p1 = 0.1, .p2 = 0.9, .gamma = 0.35, .dt = 0.05, .noiseAmplitude = 0.05,
							.seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1400,
				.colorMin = 0.2,
				.colorMax = 2.6
			},
			{
				.name = "Schnakenberg: Stripes & Labyrinths",
				.description = "Near-zero quadratic resonance (a=0.02, b=1.95) selects labyrinthine stripes.",
				.params = { .kind = ModelKind::Schnakenberg, .du = 0.12, .dv = 4.8, .p1 = 0.02, .p2 = 1.95, .gamma = 0.35, .dt = 0.04, .noiseAmplitude = 0.08,
							.seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1600,
				.colorMin = 0.5,
				.colorMax = 3.5
			},

			// ---- 4. Thomas (1975) / Murray Mammalian Coats ----
			{
				.name = "Thomas: Mammalian Spots (Murray)",
				.description = "Substrate-inhibited enzyme kinetics producing mammalian coat spots.",
				.params = { .kind = ModelKind::Thomas, .du = 0.15, .dv = 4.5, .p1 = 92.0, .p2 = 64.0, .p3 = 18.5, .p4 = 0.1, .gamma = 0.12, .dt = 0.025,
							.noiseAmplitude = 0.2, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::ZeroFlux, .displayV = false },
				.warmupSteps = 1800,
				.colorMin = 2.0,
				.colorMax = 20.0
			},
			{
				.name = "Thomas: Zebra Stripes",
				.description = "Higher substrate supply shifts Thomas kinetics into stripes.",
				.params = { .kind = ModelKind::Thomas, .du = 0.15, .dv = 4.5, .p1 = 108.0, .p2 = 74.0, .p3 = 18.5, .p4 = 0.1, .gamma = 0.12, .dt = 0.025,
							.noiseAmplitude = 0.2, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::ZeroFlux, .displayV = false },
				.warmupSteps = 1800,
				.colorMin = 5.0,
				.colorMax = 28.0
			},

			// ---- 5. FitzHugh-Nagumo (1961/1962) ----
			{
				.name = "FitzHugh-Nagumo: Turing Labyrinth",
				.description = "Fast inhibitor diffusion creates stationary excitable labyrinths.",
				.params = { .kind = ModelKind::FitzHughNagumo, .du = 0.25, .dv = 4.0, .p1 = 0.0, .p2 = 0.8, .p3 = 1.5, .gamma = 0.6, .dt = 0.05,
							.noiseAmplitude = 0.1, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1200,
				.colorMin = -1.2,
				.colorMax = 1.2
			},
			{
				.name = "FitzHugh-Nagumo: Nerve Spiral Wave",
				.description = "Excitable medium with zero inhibitor diffusion generating rotating spirals.",
				.params = { .kind = ModelKind::FitzHughNagumo, .du = 0.6, .dv = 0.0, .p1 = 0.0, .p2 = 0.5, .p3 = 0.05, .gamma = 1.0, .dt = 0.05,
							.noiseAmplitude = 0.0, .seed = SeedKind::SpiralCrossField, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::ZeroFlux, .displayV = false },
				.warmupSteps = 800,
				.colorMin = -1.2,
				.colorMax = 1.2
			},

			// ---- 6. Gierer-Meinhardt (1972) ----
			{
				.name = "Gierer-Meinhardt: Leopard Spots",
				.description = "Foundational activator-inhibitor morphogenesis model (Hydra & feline spots).",
				.params = { .kind = ModelKind::GiererMeinhardt, .du = 0.08, .dv = 3.2, .p1 = 1.0, .p2 = 1.0, .p3 = 0.04, .p4 = 0.01, .gamma = 0.35, .dt = 0.04,
							.noiseAmplitude = 0.08, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1500,
				.colorMin = 0.0,
				.colorMax = 3.5
			},
			{
				.name = "Gierer-Meinhardt: Jaguar Rosettes & Stripes",
				.description = "Activator saturation (kappa=0.12) morphs spots into stripes and rosettes.",
				.params = { .kind = ModelKind::GiererMeinhardt, .du = 0.12, .dv = 6.0, .p1 = 0.7, .p2 = 1.0, .p3 = 0.12, .p4 = 0.01, .gamma = 0.5, .dt = 0.04,
							.noiseAmplitude = 0.08, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1800,
				.colorMin = 0.0,
				.colorMax = 2.5
			},

			// ---- 7. Lengyel-Epstein (1991, CIMA reaction) ----
			{
				.name = "Lengyel-Epstein: CIMA Honeycombs",
				.description = "First experimentally observed chemical Turing pattern (CIMA gel reactor).",
				.params = { .kind = ModelKind::LengyelEpstein, .du = 0.2, .dv = 6.0, .p1 = 12.0, .p2 = 0.65, .p3 = 10.0, .gamma = 0.25, .dt = 0.02,
							.noiseAmplitude = 0.1, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1800,
				.colorMin = 0.5,
				.colorMax = 5.0
			},
			{
				.name = "Lengyel-Epstein: CIMA Stripes",
				.description = "Higher malonic acid supply a=14 yields mixed stripes and spots.",
				.params = { .kind = ModelKind::LengyelEpstein, .du = 0.2, .dv = 6.0, .p1 = 14.0, .p2 = 0.85, .p3 = 10.0, .gamma = 0.25, .dt = 0.02,
							.noiseAmplitude = 0.1, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1800,
				.colorMin = 0.5,
				.colorMax = 6.5
			},

			// ---- 8. BVAM (Barrio-Varea-Aragon-Maini 1999) ----
			{
				.name = "BVAM: Zebrafish Stripes (C=0)",
				.description = "Pure cubic symmetry (C=0) produces classic zebrafish/angelfish stripes.",
				.params = { .kind = ModelKind::Bvam, .du = 0.20, .dv = 2.0, .p1 = 0.899, .p2 = -1.35, .p3 = 0.0, .p4 = -1.10, .gamma = 0.8, .dt = 0.04,
							.noiseAmplitude = 0.1, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1400,
				.colorMin = -1.2,
				.colorMax = 1.2
			},
			{
				.name = "BVAM: Leopard Fish Spots (C=-1.5)",
				.description = "Negative quadratic coupling C=-1.5 breaks stripe symmetry into spots.",
				.params = { .kind = ModelKind::Bvam, .du = 0.20, .dv = 2.0, .p1 = 0.899, .p2 = -1.35, .p3 = -1.5, .p4 = -1.10, .gamma = 0.8, .dt = 0.04,
							.noiseAmplitude = 0.1, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1400,
				.colorMin = -1.2,
				.colorMax = 1.5
			},
			{
				.name = "BVAM: Pufferfish Reticular Web (C=+1.5)",
				.description = "Positive quadratic coupling C=+1.5 forms inverted honeycomb webs.",
				.params = { .kind = ModelKind::Bvam, .du = 0.20, .dv = 2.0, .p1 = 0.899, .p2 = -1.35, .p3 = 1.5, .p4 = -1.10, .gamma = 0.8, .dt = 0.04,
							.noiseAmplitude = 0.1, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1400,
				.colorMin = -1.5,
				.colorMax = 1.2
			},

			// ---- 9. Barkley (1991) ----
			{
				.name = "Barkley: Cardiac Spiral Wave",
				.description = "Razor-sharp Archimedean spiral wave in excitable cardiac tissue.",
				.params = { .kind = ModelKind::Barkley, .du = 0.6, .dv = 0.0, .p1 = 0.75, .p2 = 0.06, .p3 = 0.02, .dt = 0.015, .noiseAmplitude = 0.0,
							.seed = SeedKind::SpiralCrossField, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::ZeroFlux, .displayV = false },
				.warmupSteps = 800,
				.colorMin = 0.0,
				.colorMax = 1.0
			},
			{
				.name = "Barkley: Tight Meandering Spiral",
				.description = "Lower threshold b=0.02 (Barkley 1991) creates tight flower-meandering spiral cores.",
				.params = { .kind = ModelKind::Barkley, .du = 0.6, .dv = 0.0, .p1 = 0.75, .p2 = 0.02, .p3 = 0.02, .dt = 0.015, .noiseAmplitude = 0.0,
							.seed = SeedKind::SpiralCrossField, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::ZeroFlux, .displayV = false },
				.warmupSteps = 800,
				.colorMin = 0.0,
				.colorMax = 1.0
			},

			// ---- 10. Oregonator (Field-Koros-Noyes 1974) ----
			{
				.name = "Oregonator: Belousov-Zhabotinsky Spirals",
				.description = "Real FKN chemical kinetics of the Belousov-Zhabotinsky spiral reaction.",
				.params = { .kind = ModelKind::Oregonator, .du = 0.8, .dv = 0.0, .p1 = 0.04, .p2 = 1.4, .p3 = 0.002, .dt = 0.004, .noiseAmplitude = 0.0,
							.seed = SeedKind::SpiralCrossField, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::ZeroFlux, .displayV = false },
				.warmupSteps = 1000,
				.colorMin = 0.0,
				.colorMax = 0.9
			},
			{
				.name = "Oregonator: BZ Target Pacemaker Waves",
				.description = "Concentric chemical target waves radiating from a central pacemaker.",
				.params = { .kind = ModelKind::Oregonator, .du = 0.8, .dv = 0.0, .p1 = 0.05, .p2 = 1.0, .p3 = 0.002, .dt = 0.004, .noiseAmplitude = 0.0,
							.seed = SeedKind::CenterPatch, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::ZeroFlux, .displayV = false },
				.warmupSteps = 1000,
				.colorMin = 0.0,
				.colorMax = 0.9
			},

			// ---- 11. Klausmeier (1999) Semi-Arid Vegetation ----
			{
				.name = "Klausmeier: Tiger Bush (Migrating Slope Bands)",
				.description = "Downhill water runoff (advection nu=0.8) creates uphill-migrating vegetation stripes.",
				.params = { .kind = ModelKind::Klausmeier, .du = 8.0, .dv = 0.10, .advectionX = 0.8, .p1 = 1.10, .p2 = 0.45, .gamma = 0.8, .dt = 0.04,
							.noiseAmplitude = 0.15, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = true },
				.warmupSteps = 1600,
				.colorMin = 0.0,
				.colorMax = 6.0
			},
			{
				.name = "Klausmeier: Leopard Bush / Fairy Circles",
				.description = "Flat semi-arid terrain (nu=0) forms spotted vegetation & Namibian fairy circles.",
				.params = { .kind = ModelKind::Klausmeier, .du = 8.0, .dv = 0.10, .advectionX = 0.0, .p1 = 1.00, .p2 = 0.45, .gamma = 0.8, .dt = 0.04,
							.noiseAmplitude = 0.15, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::Periodic, .displayV = true },
				.warmupSteps = 1600,
				.colorMin = 0.0,
				.colorMax = 5.0
			},

			// ---- 12. Mimura-Murray (1978) Ecological Prey-Predator ----
			{
				.name = "Mimura-Murray: Plankton Bloom Patchiness",
				.description = "Prey-predator diffusion instability creating spatial ecological clusters.",
				.params = { .kind = ModelKind::MimuraMurray, .du = 0.12, .dv = 4.8, .p1 = 35.0, .p2 = 16.0, .p3 = 9.0, .p4 = 0.4, .gamma = 0.2, .dt = 0.02,
							.noiseAmplitude = 0.25, .seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::ImexAdi, .bc = BcKind::ZeroFlux, .displayV = false },
				.warmupSteps = 1600,
				.colorMin = 1.0,
				.colorMax = 10.0
			},

			// ---- 13. Swift-Hohenberg (1977) ----
			{
				.name = "Swift-Hohenberg: Fingerprint Ridges",
				.description = "4th-order pattern formation modeling dermal/fingerprint ridges & labyrinths.",
				.params = { .kind = ModelKind::SwiftHohenberg, .du = 1.0, .dv = 0.0, .p1 = 0.3, .p2 = 0.0, .p3 = 0.7, .dt = 0.025, .noiseAmplitude = 0.1,
							.seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::Rk4, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1000,
				.colorMin = -0.8,
				.colorMax = 0.8
			},
			{
				.name = "Swift-Hohenberg: Hexagonal Cellular Buckling",
				.description = "Quadratic term g=0.9 with k0=0.8 selects crisp hexagonal cellular lattices.",
				.params = { .kind = ModelKind::SwiftHohenberg, .du = 1.0, .dv = 0.0, .p1 = 0.15, .p2 = 0.9, .p3 = 0.8, .dt = 0.025, .noiseAmplitude = 0.15,
							.seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::Rk4, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1000,
				.colorMin = -0.8,
				.colorMax = 1.4
			},

			// ---- 14. Cahn-Hilliard (1958) ----
			{
				.name = "Cahn-Hilliard: Spinodal Phase Separation",
				.description = "Conserved 4th-order bicontinuous phase separation (cell condensates / membranes).",
				.params = { .kind = ModelKind::CahnHilliard, .du = 1.0, .dv = 0.0, .p1 = 1.0, .p2 = 1.0, .dt = 0.008, .noiseAmplitude = 0.08, .meanBias = 0.0,
							.seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::Rk4, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1000,
				.colorMin = -1.0,
				.colorMax = 1.0
			},
			{
				.name = "Cahn-Hilliard: Lipid Raft Droplets",
				.description = "Off-critical composition (mean=-0.35) nucleates coarsening membrane rafts.",
				.params = { .kind = ModelKind::CahnHilliard, .du = 1.0, .dv = 0.0, .p1 = 1.0, .p2 = 1.0, .dt = 0.008, .noiseAmplitude = 0.08, .meanBias = -0.35,
							.seed = SeedKind::RandomEquilibrium, .integrator = IntegratorKind::Rk4, .bc = BcKind::Periodic, .displayV = false },
				.warmupSteps = 1000,
				.colorMin = -1.0,
				.colorMax = 1.0
			}
		};
	}
}	 // namespace tp
