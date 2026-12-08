#include "TuringPatterns/Models.h"
#include "TuringPatterns/Presets.h"
#include "TuringPatterns/ReactionDiffusionSolver.h"

#include <ImVis/ImVis.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace
{
	constexpr std::array<std::string_view, 3> integratorNames { "IMEX-ADI (Implicit Diffusion)", "RK4 (Explicit)", "Explicit Euler" };
	constexpr std::array<std::string_view, 2> bcNames { "Periodic", "Zero-Flux (Neumann)" };
	constexpr std::array<std::string_view, 5> seedNames { "Random Equilibrium", "Center Patch", "Multi-Patch", "Spiral Cross-Field", "Band Stripes" };
	constexpr std::array<std::string_view, 5> preset3DNames {
		"3D Gray-Scott Coral",
		"3D Schnakenberg Spots",
		"3D Gierer-Meinhardt Morphogenesis",
		"3D Swift-Hohenberg Ridges",
		"3D Cahn-Hilliard Spinodal Foam"
	};

	constexpr auto viewerProvider = la::host::defaultHostDomain;

	struct State2D
	{
		tp::ReactionDiffusionSolver<2, double, viewerProvider> solver {};
		tp::ModelParams params {};
		int gridN = 96;
		std::uint64_t rngSeed = 42;
		double colorMin = 0.0;
		double colorMax = 1.0;
		bool autoScale = true;
		bool showSurface = false;
		la::RowWiseMatrix<double, viewerProvider> displayMat {};
		ImVis::Camera3D cam = ImVis::Camera3D::View(-36.0f, 30.0f, 3.2f);

		void SyncDisplay() noexcept
		{
			const auto& src = solver.DisplayField();
			const std::size_t nx = src.Rows();
			const std::size_t ny = src.Cols();
			if (displayMat.Rows() != ny || displayMat.Cols() != nx)
				displayMat = la::RowWiseMatrix<double, viewerProvider>(ny, nx);

			double lo = src(0, 0);
			double hi = lo;
			for (std::size_t j = 0; j < ny; ++j)
			{
				for (std::size_t i = 0; i < nx; ++i)
				{
					const double val = src(i, j);
					displayMat(j, i) = val;
					lo = std::min(lo, val);
					hi = std::max(hi, val);
				}
			}
			if (autoScale)
			{
				colorMin = lo;
				colorMax = (hi - lo > 1e-6) ? hi : (lo + 1.0);
			}
		}

		void ApplyPreset(const tp::PatternPreset& preset)
		{
			params = preset.params;
			colorMin = preset.colorMin;
			colorMax = preset.colorMax;
			Reset();
		}

		void Reset()
		{
			const auto n = static_cast<std::size_t>(std::clamp(gridN, 32, 256));
			solver.Initialize(params, { n, n }, rngSeed);
			SyncDisplay();
		}

		void StepOnce()
		{
			solver.SetParams(params);
			solver.Step();
			SyncDisplay();
		}
	};

	struct State3D
	{
		tp::ReactionDiffusionSolver<3, double, viewerProvider> solver {};
		tp::ModelParams params {};
		std::size_t presetIdx = 0;
		int gridN = 28;
		std::uint64_t rngSeed = 101;
		std::vector<double> volData {};
		double sliceX = 0.5;
		double sliceY = 0.5;
		double sliceZ = 0.5;
		float opacity = 2.2f;
		ImVis::Camera3D camSlice = ImVis::Camera3D::View(-35.0f, 28.0f, 3.2f);
		ImVis::Camera3D camVol = ImVis::Camera3D::View(-40.0f, 25.0f, 3.2f);

		void SyncVolume() noexcept
		{
			const auto& src = solver.DisplayField();
			const std::size_t nx = src.Rows();
			const std::size_t ny = src.Cols();
			const std::size_t nz = src.Slices();
			volData.resize(nx * ny * nz);
			double lo = src(0, 0, 0);
			double hi = lo;
			for (std::size_t k = 0; k < nz; ++k)
			{
				for (std::size_t j = 0; j < ny; ++j)
				{
					for (std::size_t i = 0; i < nx; ++i)
					{
						const double val = src(i, j, k);
						lo = std::min(lo, val);
						hi = std::max(hi, val);
					}
				}
			}
			const double invSpan = (hi - lo > 1e-8) ? (1.0 / (hi - lo)) : 1.0;
			for (std::size_t k = 0; k < nz; ++k)
				for (std::size_t j = 0; j < ny; ++j)
					for (std::size_t i = 0; i < nx; ++i)
						volData[(k * ny + j) * nx + i] = (src(i, j, k) - lo) * invSpan;
		}

		void LoadPreset(const std::size_t idx)
		{
			presetIdx = idx;
			switch (idx)
			{
				case 0: // 3D Gray-Scott Coral
					params = { .kind = tp::ModelKind::GrayScott, .du = 0.16, .dv = 0.08, .p1 = 0.0545, .p2 = 0.062, .dt = 0.8, .noiseAmplitude = 0.05,
							   .seed = tp::SeedKind::CenterPatch, .integrator = tp::IntegratorKind::ImexAdi, .bc = tp::BcKind::Periodic, .displayV = true };
					break;
				case 1: // 3D Schnakenberg Spots
					params = { .kind = tp::ModelKind::Schnakenberg, .du = 0.08, .dv = 3.2, .p1 = 0.1, .p2 = 0.9, .gamma = 0.15, .dt = 0.2, .noiseAmplitude = 0.08,
							   .seed = tp::SeedKind::RandomEquilibrium, .integrator = tp::IntegratorKind::ImexAdi, .bc = tp::BcKind::Periodic, .displayV = false };
					break;
				case 2: // 3D Gierer-Meinhardt
					params = { .kind = tp::ModelKind::GiererMeinhardt, .du = 0.08, .dv = 3.2, .p1 = 0.8, .p2 = 1.0, .p3 = 0.2, .p4 = 0.01, .gamma = 0.15, .dt = 0.15,
							   .noiseAmplitude = 0.08, .seed = tp::SeedKind::RandomEquilibrium, .integrator = tp::IntegratorKind::ImexAdi, .bc = tp::BcKind::Periodic,
							   .displayV = false };
					break;
				case 3: // 3D Swift-Hohenberg
					params = { .kind = tp::ModelKind::SwiftHohenberg, .du = 1.0, .dv = 0.0, .p1 = 0.3, .p2 = 0.8, .p3 = 0.7, .dt = 0.015, .noiseAmplitude = 0.1,
							   .seed = tp::SeedKind::RandomEquilibrium, .integrator = tp::IntegratorKind::Rk4, .bc = tp::BcKind::Periodic, .displayV = false };
					break;
				case 4: // 3D Cahn-Hilliard Spinodal Foam
				default:
					params = { .kind = tp::ModelKind::CahnHilliard, .du = 1.0, .dv = 0.0, .p1 = 1.0, .p2 = 1.0, .dt = 0.01, .noiseAmplitude = 0.08, .meanBias = 0.0,
							   .seed = tp::SeedKind::RandomEquilibrium, .integrator = tp::IntegratorKind::Rk4, .bc = tp::BcKind::Periodic, .displayV = false };
					break;
			}
			Reset();
		}

		void Reset()
		{
			const auto n = static_cast<std::size_t>(std::clamp(gridN, 12, 48));
			solver.Initialize(params, { n, n, n }, rngSeed);
			SyncVolume();
		}

		void StepOnce()
		{
			solver.SetParams(params);
			solver.Step();
			SyncVolume();
		}
	};
}	 // namespace

int main(const int argc, char** const argv)
{
	bool captureDocs = false;
	bool captureGifs = false;
	std::filesystem::path captureDir = "docs/images";
	for (int i = 1; i < argc; ++i)
	{
		const std::string_view arg(argv[i]);
		if (arg == "--capture-docs")
		{
			captureDocs = true;
			if (i + 1 < argc && argv[i + 1][0] != '-')
				captureDir = argv[++i];
		}
		else if (arg == "--capture-gifs")
		{
			captureGifs = true;
			if (i + 1 < argc && argv[i + 1][0] != '-')
				captureDir = argv[++i];
		}
	}

	const bool offscreenCapture = captureDocs || captureGifs;
	if (offscreenCapture)
		std::filesystem::create_directories(captureDir);

	ImVis::App app({ .title = "TuringPatterns - Biomathematical Reaction-Diffusion Lab (2D / 3D)",
					 .width = captureGifs ? 1200 : (captureDocs ? 1440 : 1680),
					 .height = captureGifs ? 700 : (captureDocs ? 840 : 980),
					 .vsync = !offscreenCapture,
					 .visible = !offscreenCapture });
	if (!app.IsValid())
		return 1;

	const auto presets = tp::BuildAllPresets();
	std::vector<std::string_view> presetLabels;
	presetLabels.reserve(presets.size());
	for (const auto& pr : presets)
		presetLabels.push_back(pr.name);

	std::array<std::string_view, tp::modelCount> modelLabels {};
	for (std::size_t i = 0; i < tp::modelCount; ++i)
		modelLabels[i] = tp::GetModelMeta(static_cast<tp::ModelKind>(i)).name;

	std::size_t selectedPreset = 1; // Gray-Scott: Coral Growth
	State2D state2D {};
	state2D.ApplyPreset(presets[selectedPreset]);

	State3D state3D {};
	state3D.LoadPreset(4); // 3D Cahn-Hilliard Spinodal Foam

	int activeTab = 0;
	bool playing = !offscreenCapture;
	int stepsPerFrame = 8;
	int gifFps = 20;
	bool showContours = false;
	ImVis::Colormap cmap = ImVis::Colormap::Jet;
	std::string exportStatus {};

	struct DocShot
	{
		int tabIndex;
		std::size_t presetIdx;
		ImVis::Colormap colormap;
		std::string filename;
	};
	const std::array<DocShot, 8> docShots {
		DocShot { 0, 1, ImVis::Colormap::Magma, "gray_scott_coral.png" },
		DocShot { 0, 14, ImVis::Colormap::Inferno, "gierer_meinhardt_rosettes.png" },
		DocShot { 0, 15, ImVis::Colormap::Viridis, "lengyel_epstein_cima.png" },
		DocShot { 0, 19, ImVis::Colormap::Parula, "bvam_fish_skin.png" },
		DocShot { 0, 20, ImVis::Colormap::Plasma, "barkley_cardiac_spiral.png" },
		DocShot { 0, 24, ImVis::Colormap::Viridis, "klausmeier_tiger_bush.png" },
		DocShot { 0, 27, ImVis::Colormap::CoolWarm, "swift_hohenberg_fingerprints.png" },
		DocShot { 1, 4, ImVis::Colormap::Inferno, "turing_3d_volume.png" }
	};
	std::size_t docShotIdx = 0;
	int docShotFrames = 0;
	bool docShotPrepared = false;

	struct GifShot
	{
		int tabIndex;
		std::size_t presetIdx;
		ImVis::Colormap colormap;
		std::string filename;
		int warmupOverride;
		int totalFrames;
		int stepsPerFrame;
	};
	const std::array<GifShot, 15> gifShots {
		GifShot { 0, 1, ImVis::Colormap::Magma, "gray_scott_coral.gif", 220, 40, 14 },
		GifShot { 0, 5, ImVis::Colormap::Viridis, "brusselator_spots.gif", 120, 40, 10 },
		GifShot { 0, 7, ImVis::Colormap::Plasma, "schnakenberg_spots.gif", 120, 40, 10 },
		GifShot { 0, 9, ImVis::Colormap::Viridis, "thomas_spots.gif", 120, 40, 10 },
		GifShot { 0, 11, ImVis::Colormap::Inferno, "fitzhugh_nagumo_labyrinth.gif", 100, 40, 10 },
		GifShot { 0, 14, ImVis::Colormap::Inferno, "gierer_meinhardt_rosettes.gif", 120, 40, 10 },
		GifShot { 0, 15, ImVis::Colormap::Viridis, "lengyel_epstein_cima.gif", 120, 40, 10 },
		GifShot { 0, 19, ImVis::Colormap::Parula, "bvam_fish_skin.gif", 120, 40, 10 },
		GifShot { 0, 20, ImVis::Colormap::Plasma, "barkley_cardiac_spiral.gif", -1, 40, 8 },
		GifShot { 0, 22, ImVis::Colormap::Turbo, "oregonator_bz_spirals.gif", -1, 40, 8 },
		GifShot { 0, 24, ImVis::Colormap::Viridis, "klausmeier_tiger_bush.gif", -1, 40, 8 },
		GifShot { 0, 26, ImVis::Colormap::Parula, "mimura_murray_plankton.gif", 120, 40, 10 },
		GifShot { 0, 27, ImVis::Colormap::CoolWarm, "swift_hohenberg_fingerprints.gif", 80, 40, 8 },
		GifShot { 0, 29, ImVis::Colormap::Jet, "cahn_hilliard_spinodal.gif", 40, 40, 10 },
		GifShot { 1, 4, ImVis::Colormap::Inferno, "turing_3d_volume.gif", 80, 30, 2 }
	};
	std::size_t gifShotIdx = 0;
	int gifWarmupFrames = 0;
	std::size_t gifLastRecordedCount = 0;
	bool gifShotPrepared = false;

	app.Run([&](const ImVis::FrameContext&)
	{
		const auto toggleGifRecording = [&]()
		{
			if (app.IsRecording())
			{
				const std::size_t frames = app.RecordedFrameCount();
				app.StopRecording();
				exportStatus = std::format("Saved turing_pattern.gif ({} frames)", frames);
			}
			else
			{
				app.StartRecording("turing_pattern.gif", gifFps);
				exportStatus = "Recording turing_pattern.gif...";
			}
		};

		if (!offscreenCapture)
		{
			if (ImVis::IsShortcutPressed(ImGuiKey_S))
			{
				app.RequestScreenshot("turing_pattern.png");
				exportStatus = "Saved turing_pattern.png";
			}
			if (ImVis::IsShortcutPressed(ImGuiKey_R) || ImGui::IsKeyPressed(ImGuiKey_F9, false))
			{
				toggleGifRecording();
			}
		}

		if (captureDocs && docShotIdx < docShots.size() && !docShotPrepared)
		{
			const auto& shot = docShots[docShotIdx];
			activeTab = shot.tabIndex;
			cmap = shot.colormap;
			if (shot.tabIndex == 0)
			{
				selectedPreset = shot.presetIdx;
				state2D.gridN = 112;
				state2D.autoScale = true;
				state2D.showSurface = false;
				state2D.ApplyPreset(presets[selectedPreset]);
				for (int s = 0; s < presets[selectedPreset].warmupSteps; ++s)
					state2D.StepOnce();
			}
			else
			{
				state3D.gridN = 28;
				state3D.LoadPreset(shot.presetIdx);
				for (int s = 0; s < 160; ++s)
					state3D.StepOnce();
			}
			docShotPrepared = true;
			docShotFrames = 0;
		}

		if (captureGifs && gifShotIdx < gifShots.size() && !gifShotPrepared)
		{
			const auto& shot = gifShots[gifShotIdx];
			activeTab = shot.tabIndex;
			cmap = shot.colormap;
			if (shot.tabIndex == 0)
			{
				selectedPreset = shot.presetIdx;
				state2D.gridN = 112;
				state2D.autoScale = true;
				state2D.showSurface = false;
				state2D.ApplyPreset(presets[selectedPreset]);
				const int warmup = (shot.warmupOverride >= 0) ? shot.warmupOverride : presets[selectedPreset].warmupSteps;
				for (int s = 0; s < warmup; ++s)
					state2D.StepOnce();
			}
			else
			{
				state3D.gridN = 28;
				state3D.LoadPreset(shot.presetIdx);
				const int warmup = (shot.warmupOverride >= 0) ? shot.warmupOverride : 80;
				for (int s = 0; s < warmup; ++s)
					state3D.StepOnce();
			}
			gifShotPrepared = true;
			gifWarmupFrames = 0;
			gifLastRecordedCount = 0;
		}

		int forcedTab = -1;
		if (captureDocs && docShotIdx < docShots.size())
			forcedTab = docShots[docShotIdx].tabIndex;
		else if (captureGifs && gifShotIdx < gifShots.size())
			forcedTab = gifShots[gifShotIdx].tabIndex;

		ImVis::MainMenuBar([&]()
		{
			ImVis::Menu("File", [&]()
			{
				if (ImVis::MenuItem("Export PNG (turing_pattern.png)", "Ctrl+S"))
				{
					app.RequestScreenshot("turing_pattern.png");
					exportStatus = "Saved turing_pattern.png";
				}
				if (ImVis::MenuItem(app.IsRecording() ? "Stop GIF Recording" : "Record GIF (turing_pattern.gif)", "Ctrl+R / F9"))
				{
					toggleGifRecording();
				}
				ImVis::Separator();
				if (ImVis::MenuItem("Quit", "Alt+F4"))
					app.RequestClose();
			});
		});

		ImVis::DockSpaceLeftCenter("Controls", "Simulation", 0.27f);

		ImVis::Window("Controls", [&]()
		{
			ImVis::SeparatorText("Playback");
			if (ImVis::Button(playing ? "Pause" : "Play", { 85.0f, 0.0f }))
				playing = !playing;
			ImVis::SameLine();
			if (ImVis::Button("Step", { 70.0f, 0.0f }))
			{
				if (activeTab == 0)
					state2D.StepOnce();
				else
					state3D.StepOnce();
			}
			ImVis::SameLine();
			if (ImVis::Button("Reset", { 70.0f, 0.0f }))
			{
				if (activeTab == 0)
					state2D.Reset();
				else
					state3D.Reset();
			}
			ImVis::Slider("Steps / Frame", stepsPerFrame, 1, 40);

			if (activeTab == 0)
			{
				ImVis::SeparatorText("Biomathematical Preset");
				if (ImVis::Combo("Preset##2D", selectedPreset, presetLabels))
					state2D.ApplyPreset(presets[selectedPreset]);

				const auto meta = tp::GetModelMeta(state2D.params.kind);
				ImVis::TextWrapped(std::format("{} - {}", meta.citation, presets[selectedPreset].description));

				ImVis::SeparatorText("Model & Numerics");
				auto modelIdx = static_cast<std::size_t>(state2D.params.kind);
				if (ImVis::Combo("Model##2D", modelIdx, modelLabels))
				{
					state2D.params.kind = static_cast<tp::ModelKind>(modelIdx);
					state2D.Reset();
				}
				auto intIdx = static_cast<std::size_t>(state2D.params.integrator);
				if (ImVis::Combo("Integrator##2D", intIdx, integratorNames))
					state2D.params.integrator = static_cast<tp::IntegratorKind>(intIdx);

				auto bcIdx = static_cast<std::size_t>(state2D.params.bc);
				if (ImVis::Combo("Boundary##2D", bcIdx, bcNames))
				{
					state2D.params.bc = static_cast<tp::BcKind>(bcIdx);
					state2D.Reset();
				}

				auto seedIdx = static_cast<std::size_t>(state2D.params.seed);
				if (ImVis::Combo("Seed##2D", seedIdx, seedNames))
				{
					state2D.params.seed = static_cast<tp::SeedKind>(seedIdx);
					state2D.Reset();
				}

				if (ImVis::Slider("Grid N##2D", state2D.gridN, 32, 200))
					state2D.Reset();
				ImVis::Slider("dt##2D", state2D.params.dt, 0.002, 1.5);

				if (ImVis::Button("Reseed RNG", { 115.0f, 0.0f }))
				{
					state2D.rngSeed += 1337;
					state2D.Reset();
				}
				ImVis::SameLine();
				if (ImVis::Button("Perturb Center", { 125.0f, 0.0f }))
				{
					state2D.solver.PerturbCenter();
					state2D.SyncDisplay();
				}

				ImVis::SeparatorText("Reaction & Diffusion Parameters");
				if (!meta.fourthOrder)
				{
					ImVis::Slider("D_u##2D", state2D.params.du, 0.0, 4.0);
					if (!meta.singleField)
						ImVis::Slider("D_v##2D", state2D.params.dv, 0.0, 12.0);
				}
				if (meta.hasAdvection)
					ImVis::Slider("Runoff nu##2D", state2D.params.advectionX, 0.0, 2.5);

				if (!meta.p1Label.empty())
					ImVis::Slider(std::format("{}##p1", meta.p1Label), state2D.params.p1, -2.0, std::max(2.0, state2D.params.p1 * 2.0 + 1.0));
				if (!meta.p2Label.empty())
					ImVis::Slider(std::format("{}##p2", meta.p2Label), state2D.params.p2, -2.0, std::max(2.0, state2D.params.p2 * 2.0 + 1.0));
				if (!meta.p3Label.empty())
					ImVis::Slider(std::format("{}##p3", meta.p3Label), state2D.params.p3, -3.0, std::max(3.0, state2D.params.p3 * 2.0 + 1.0));
				if (!meta.p4Label.empty())
					ImVis::Slider(std::format("{}##p4", meta.p4Label), state2D.params.p4, -2.0, std::max(2.0, state2D.params.p4 * 2.0 + 1.0));
				if (!meta.fourthOrder && state2D.params.kind != tp::ModelKind::GrayScott && state2D.params.kind != tp::ModelKind::Barkley
					&& state2D.params.kind != tp::ModelKind::Oregonator)
				{
					ImVis::Slider("Rate gamma##2D", state2D.params.gamma, 0.005, 2.0);
				}
				if (state2D.params.kind == tp::ModelKind::CahnHilliard)
				{
					if (ImVis::Slider("Mean Bias##CH", state2D.params.meanBias, -0.6, 0.6))
						state2D.Reset();
				}

				if (!meta.singleField)
				{
					if (ImVis::Checkbox("Visualize v (instead of u)", state2D.params.displayV))
						state2D.SyncDisplay();
				}
				ImVis::Checkbox("Auto Color Scale", state2D.autoScale);
				ImVis::Checkbox("Show 3D Surface", state2D.showSurface);
				ImVis::Text(std::format("t = {:.2f}  (step {})  range=[{:.3f}, {:.3f}]", state2D.solver.Time(), state2D.solver.Steps(), state2D.colorMin,
										state2D.colorMax));
			}
			else
			{
				ImVis::SeparatorText("3D Morphogenesis");
				if (ImVis::Combo("3D Preset##3D", state3D.presetIdx, preset3DNames))
					state3D.LoadPreset(state3D.presetIdx);
				if (ImVis::Slider("Grid N##3D", state3D.gridN, 14, 42))
					state3D.Reset();
				ImVis::Slider("dt##3D", state3D.params.dt, 0.005, 1.0);
				ImVis::Slider("Slice X", state3D.sliceX, 0.0, 1.0);
				ImVis::Slider("Slice Y", state3D.sliceY, 0.0, 1.0);
				ImVis::Slider("Slice Z", state3D.sliceZ, 0.0, 1.0);
				ImVis::Slider("Opacity", state3D.opacity, 0.3f, 5.0f);
				ImVis::Text(std::format("3D: t = {:.2f}  (step {})", state3D.solver.Time(), state3D.solver.Steps()));
			}

			ImVis::SeparatorText("Appearance");
			ImVis::ColormapPicker("Colormap", cmap);
			ImVis::Checkbox("Overlay Contours", showContours);

			ImVis::SeparatorText("Export");
			ImVis::Slider("GIF FPS", gifFps, 5, 60);
			if (ImVis::Button(app.IsRecording() ? "Stop GIF Recording (Ctrl+R)" : "Record GIF (Ctrl+R)"))
				toggleGifRecording();

			if (!exportStatus.empty())
			{
				ImVis::Separator();
				ImVis::TextWrapped(exportStatus);
			}
		});

		if (playing)
		{
			const int nSteps = (activeTab == 0) ? stepsPerFrame : std::min(stepsPerFrame, 4);
			for (int s = 0; s < nSteps; ++s)
			{
				if (activeTab == 0)
					state2D.StepOnce();
				else
					state3D.StepOnce();
			}
		}

		ImVis::Window("Simulation", [&]()
		{
			ImVis::TabBar("TuringTabs", [&]()
			{
				ImVis::TabItem("2D Turing Lab", forcedTab == 0, [&]()
				{
					activeTab = 0;
					const ImVis::Vec2 avail = ImVis::GetContentRegionAvail();
					const double lo = state2D.colorMin;
					const double hi = state2D.colorMax;
					const std::string fieldLbl = state2D.params.displayV ? "v" : "u";
					const auto meta = tp::GetModelMeta(state2D.params.kind);

					if (!state2D.showSurface)
					{
						ImVis::Plot2D(std::format("{}##Heat2D", meta.name), { .size = { avail.x - 76.0f, avail.y }, .equalAspect = true, .colormap = cmap },
									  [&](ImVis::Axes2D& ax)
									  {
										  ax.XLabel("x").YLabel("y");
										  ax.Imagesc(state2D.displayMat, "TuringTex2D", { 0.0, 1.0 }, { 0.0, 1.0 }, lo, hi, cmap, showContours,
													 ImVis::RenderBackend::GpuShader);
									  });
						ImVis::SameLine();
						ImVis::Colorbar(fieldLbl, lo, hi, cmap, { 64.0f, avail.y });
					}
					else
					{
						const float halfW = std::max(260.0f, (avail.x - 16.0f) * 0.5f);
						ImVis::Table("TuringTbl2D", 2, { .rowBg = false, .borders = false }, [&](const ImVis::TableScope& t)
						{
							t.NextRow();
							t.NextColumn();
							ImVis::Plot2D(std::format("{} (2D Heatmap)##Heat2D", meta.name),
										  { .size = { halfW - 76.0f, avail.y }, .equalAspect = true, .colormap = cmap },
										  [&](ImVis::Axes2D& ax)
										  {
											  ax.XLabel("x").YLabel("y");
											  ax.Imagesc(state2D.displayMat, "TuringTex2D", { 0.0, 1.0 }, { 0.0, 1.0 }, lo, hi, cmap, showContours,
														 ImVis::RenderBackend::GpuShader);
										  });
							ImVis::SameLine();
							ImVis::Colorbar(fieldLbl, lo, hi, cmap, { 64.0f, avail.y });

							t.NextColumn();
							ImVis::Plot3D(std::format("{} (3D Height)##Surf2D", meta.name), state2D.cam,
										  { .size = { halfW, avail.y }, .colormap = cmap, .showColorbar = false },
										  [&](ImVis::Axes3D& ax)
										  {
											  ax.Title(std::format("{} - {}(x, y, t)", meta.name, fieldLbl));
											  ax.Labels("x", "y", fieldLbl);
											  ax.ZLim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo));
											  ax.Surf(state2D.displayMat, { .domainX = { 0.0, 1.0 }, .domainY = { 0.0, 1.0 }, .wireframe = false, .showEdges = false,
																			.floorContours = showContours });
										  });
						});
					}
				});

				ImVis::TabItem("3D Turing Lab", forcedTab == 1, [&]()
				{
					activeTab = 1;
					const auto n = static_cast<std::size_t>(std::clamp(state3D.gridN, 12, 48));
					const ImVis::Data::Volume3DView<double> volView {
						.data = state3D.volData.data(),
						.rows = n,
						.cols = n,
						.slices = n,
						.strideRow = n,
						.strideCol = 1,
						.strideSlice = n * n,
						.location = ImVis::Data::MemoryLocation::Host,
						.glBufferId = 0
					};
					const ImVis::Vec2 avail = ImVis::GetContentRegionAvail();
					const float halfW = std::max(260.0f, (avail.x - 16.0f) * 0.5f);
					ImVis::Table("TuringTbl3D", 2, { .rowBg = false, .borders = false }, [&](const ImVis::TableScope& t)
					{
						t.NextRow();
						t.NextColumn();
						ImVis::Plot3D("3D Orthogonal Slices##TuringSlice3D", state3D.camSlice,
									  { .size = { halfW, avail.y }, .colormap = cmap, .showColorbar = false },
									  [&](ImVis::Axes3D& ax)
									  {
										  ax.Title("Slice3D - 3D Turing Morphogenesis");
										  ax.Labels("x", "y", "z");
										  ax.Slice3D(volView, { .domainX = { 0.0, 1.0 }, .domainY = { 0.0, 1.0 }, .domainZ = { 0.0, 1.0 }, .sliceX = state3D.sliceX,
																.sliceY = state3D.sliceY, .sliceZ = state3D.sliceZ });
									  });

						t.NextColumn();
						ImVis::Plot3D("3D Ray-Marched Volume##TuringVol3D", state3D.camVol,
									  { .size = { halfW - 76.0f, avail.y }, .colormap = cmap, .showColorbar = true },
									  [&](ImVis::Axes3D& ax)
									  {
										  ax.Title("VolShow - GPU Volume Render");
										  ax.Labels("x", "y", "z");
										  ax.VolShow(volView, { .domainX = { 0.0, 1.0 }, .domainY = { 0.0, 1.0 }, .domainZ = { 0.0, 1.0 },
																.opacityScale = state3D.opacity, .numSteps = 96 });
									  });
					});
				});
			});
		});

		if (captureDocs)
		{
			++docShotFrames;
			if (docShotIdx < docShots.size() && docShotPrepared && docShotFrames >= 5)
			{
				const auto outPath = captureDir / docShots[docShotIdx].filename;
				std::printf("Capturing %s...\n", outPath.string().c_str());
				app.RequestScreenshot(outPath);
				++docShotIdx;
				docShotPrepared = false;
				docShotFrames = 0;
			}
			else if (docShotIdx >= docShots.size() && docShotFrames >= 2)
			{
				app.RequestClose();
			}
		}

		if (captureGifs)
		{
			if (gifShotIdx < gifShots.size() && gifShotPrepared)
			{
				const auto& shot = gifShots[gifShotIdx];
				if (!app.IsRecording())
				{
					++gifWarmupFrames;
					if (gifWarmupFrames >= 4)
					{
						const auto outPath = captureDir / shot.filename;
						std::printf("Recording %s (%d frames)...\n", outPath.string().c_str(), shot.totalFrames);
						std::fflush(stdout);
						app.StartRecording(outPath, gifFps);
						gifLastRecordedCount = 0;
						gifWarmupFrames = 0;
					}
				}
				else
				{
					const std::size_t recCount = app.RecordedFrameCount();
					if (static_cast<int>(recCount) >= shot.totalFrames)
					{
						app.StopRecording();
						std::printf("Saved %s (%zu frames)\n", (captureDir / shot.filename).string().c_str(), recCount);
						std::fflush(stdout);
						++gifShotIdx;
						gifShotPrepared = false;
						gifLastRecordedCount = 0;
						gifWarmupFrames = 0;
					}
					else if (recCount > gifLastRecordedCount)
					{
						gifLastRecordedCount = recCount;
						for (int s = 0; s < shot.stepsPerFrame; ++s)
						{
							if (shot.tabIndex == 0)
								state2D.StepOnce();
							else
								state3D.StepOnce();
						}
					}
				}
			}
			else if (gifShotIdx >= gifShots.size())
			{
				app.RequestClose();
			}
		}
	});

	return 0;
}
