#include "TuringPatterns/Models.h"
#include "TuringPatterns/Presets.h"
#include "TuringPatterns/ReactionDiffusionSolver.h"

#ifdef TP_USE_CUDA
	#include <cuda_runtime.h>
#endif

#include <gtest/gtest.h>

#include <cctype>
#include <cmath>
#include <cstddef>
#include <string>

namespace
{
	constexpr auto hostProv = la::host::defaultHostDomain;

	[[nodiscard]] double FieldSpread(const la::Matrix<double, hostProv>& field) noexcept
	{
		double lo = field(0, 0);
		double hi = lo;
		for (std::size_t j = 0; j < field.Cols(); ++j)
		{
			for (std::size_t i = 0; i < field.Rows(); ++i)
			{
				const double val = field(i, j);
				if (!std::isfinite(val))
					return -1.0;
				lo = std::min(lo, val);
				hi = std::max(hi, val);
			}
		}
		return hi - lo;
	}

	class PresetStabilityTest : public ::testing::TestWithParam<std::size_t>
	{
	};

	TEST_P(PresetStabilityTest, StaysFiniteAndDevelopsStructure)
	{
		const auto presets = tp::BuildAllPresets();
		const auto& preset = presets[GetParam()];

		tp::ReactionDiffusionSolver<2, double, hostProv> solver {};
		solver.Initialize(preset.params, { 32, 32 }, 42);
		for (int s = 0; s < 400; ++s)
			solver.Step();

		const double spread = FieldSpread(solver.DisplayField());
		EXPECT_GT(spread, 1e-6) << "Preset failed or stayed flat: " << preset.name;
		EXPECT_LT(spread, 1e4) << "Preset diverged: " << preset.name;
	}

	std::string PresetTestName(const ::testing::TestParamInfo<std::size_t>& info)
	{
		const auto presets = tp::BuildAllPresets();
		std::string name {};
		for (const char ch : presets[info.param].name)
		{
			if (std::isalnum(static_cast<unsigned char>(ch)) != 0)
				name.push_back(ch);
			else if (!name.empty() && name.back() != '_')
				name.push_back('_');
		}
		while (!name.empty() && name.back() == '_')
			name.pop_back();
		return std::to_string(info.param) + "_" + name;
	}

	INSTANTIATE_TEST_SUITE_P(AllPresets, PresetStabilityTest, ::testing::Range<std::size_t>(0, tp::BuildAllPresets().size()), PresetTestName);

	TEST(TuringModelTests, SteadyStatesAreFixedPointsOfReaction)
	{
		const auto presets = tp::BuildAllPresets();
		for (const auto& preset : presets)
		{
			const auto meta = tp::GetModelMeta(preset.params.kind);
			if (meta.fourthOrder || preset.params.kind == tp::ModelKind::Oregonator || preset.params.kind == tp::ModelKind::FitzHughNagumo)
				continue;

			const auto [uEq, vEq] = tp::ComputeSteadyState(preset.params);
			const auto [fu, gv] = tp::EvalReaction(preset.params, uEq, vEq);
			EXPECT_NEAR(fu, 0.0, 1e-5) << "Non-zero f(u*, v*) for " << preset.name;
			EXPECT_NEAR(gv, 0.0, 1e-5) << "Non-zero g(u*, v*) for " << preset.name;
		}
	}

	TEST(TuringModelTests, ImexAdiMatchesRk4AtSmallDt)
	{
		tp::ModelParams p {
			.kind = tp::ModelKind::Brusselator,
			.du = 0.5,
			.dv = 2.0,
			.p1 = 4.5,
			.p2 = 7.5,
			.gamma = 0.25,
			.dt = 0.005,
			.noiseAmplitude = 0.1,
			.seed = tp::SeedKind::RandomEquilibrium,
			.integrator = tp::IntegratorKind::ImexAdi,
			.bc = tp::BcKind::Periodic
		};

		tp::ReactionDiffusionSolver<2, double, hostProv> adi {};
		adi.Initialize(p, { 24, 24 }, 123);

		p.integrator = tp::IntegratorKind::Rk4;
		tp::ReactionDiffusionSolver<2, double, hostProv> rk4 {};
		rk4.Initialize(p, { 24, 24 }, 123);

		for (int s = 0; s < 40; ++s)
		{
			adi.Step();
			rk4.Step();
		}

		const double diffU = pde::LInfError(pde::AsConstFlatVectorView<2, double, hostProv>(adi.U()), pde::AsConstFlatVectorView<2, double, hostProv>(rk4.U()));
		const double diffV = pde::LInfError(pde::AsConstFlatVectorView<2, double, hostProv>(adi.V()), pde::AsConstFlatVectorView<2, double, hostProv>(rk4.V()));
		EXPECT_LT(diffU, 5e-3);
		EXPECT_LT(diffV, 5e-3);
	}

	TEST(TuringModelTests, CahnHilliardConservesTotalMass)
	{
		tp::ModelParams p {
			.kind = tp::ModelKind::CahnHilliard,
			.p1 = 1.0,
			.p2 = 1.0,
			.dt = 0.01,
			.noiseAmplitude = 0.1,
			.meanBias = -0.25,
			.seed = tp::SeedKind::RandomEquilibrium,
			.integrator = tp::IntegratorKind::Rk4,
			.bc = tp::BcKind::Periodic
		};

		tp::ReactionDiffusionSolver<2, double, hostProv> solver {};
		solver.Initialize(p, { 32, 32 }, 7);

		const auto sumField = [](const auto& m)
		{
			double total = 0.0;
			for (std::size_t j = 0; j < m.Cols(); ++j)
				for (std::size_t i = 0; i < m.Rows(); ++i)
					total += m(i, j);
			return total;
		};

		const double mass0 = sumField(solver.U());
		for (int s = 0; s < 100; ++s)
			solver.Step();
		const double mass1 = sumField(solver.U());

		EXPECT_NEAR(mass1, mass0, 1e-10);
	}

	TEST(TuringModelTests, ReactionDiffusion3DGrayScottAndImexAdi)
	{
		tp::ModelParams gs {
			.kind = tp::ModelKind::GrayScott,
			.du = 0.16,
			.dv = 0.08,
			.p1 = 0.0545,
			.p2 = 0.062,
			.dt = 0.8,
			.noiseAmplitude = 0.05,
			.seed = tp::SeedKind::CenterPatch,
			.integrator = tp::IntegratorKind::ExplicitEuler,
			.bc = tp::BcKind::Periodic,
			.displayV = true
		};
		tp::ReactionDiffusionSolver<3, double, hostProv> solverGs {};
		solverGs.Initialize(gs, { 14, 14, 14 }, 11);
		for (int s = 0; s < 30; ++s)
			solverGs.Step();
		EXPECT_TRUE(std::isfinite(solverGs.V()(7, 7, 7)));

		tp::ModelParams schnak {
			.kind = tp::ModelKind::Schnakenberg,
			.du = 0.08,
			.dv = 3.2,
			.p1 = 0.1,
			.p2 = 0.9,
			.gamma = 0.15,
			.dt = 0.2,
			.noiseAmplitude = 0.08,
			.seed = tp::SeedKind::RandomEquilibrium,
			.integrator = tp::IntegratorKind::ImexAdi,
			.bc = tp::BcKind::Periodic
		};
		tp::ReactionDiffusionSolver<3, double, hostProv> solverAdi {};
		solverAdi.Initialize(schnak, { 12, 12, 12 }, 19);
		for (int s = 0; s < 30; ++s)
			solverAdi.Step();
		EXPECT_TRUE(std::isfinite(solverAdi.U()(6, 6, 6)));
	}

	TEST(TuringModelTests, FloatPrecisionSupport)
	{
		tp::ModelParams gs {
			.kind = tp::ModelKind::GrayScott,
			.du = 0.16,
			.dv = 0.08,
			.p1 = 0.0367,
			.p2 = 0.0649,
			.dt = 0.8,
			.noiseAmplitude = 0.05,
			.seed = tp::SeedKind::MultiPatch,
			.integrator = tp::IntegratorKind::ExplicitEuler,
			.bc = tp::BcKind::Periodic,
			.displayV = true
		};
		tp::ReactionDiffusionSolver<2, float, hostProv> solverFloat {};
		solverFloat.Initialize(gs, { 24, 24 }, 7);
		for (int s = 0; s < 30; ++s)
			solverFloat.Step();
		EXPECT_TRUE(std::isfinite(solverFloat.V()(12, 12)));
	}

#ifdef TP_USE_CUDA
	TEST(TuringModelTests, DeviceVsHostParityAllPresets)
	{
		const auto presets = tp::BuildAllPresets();
		for (const auto& pr : presets)
		{
			SCOPED_TRACE(pr.name);
			tp::ReactionDiffusionSolver<2, double, hostProv> hostSolver {};
			tp::ReactionDiffusionSolver<2, double, la::MemoryDomain::Device> devSolver {};
			hostSolver.Initialize(pr.params, { 24, 24 }, 42);
			devSolver.Initialize(pr.params, { 24, 24 }, 42);

			for (int s = 0; s < 15; ++s)
			{
				hostSolver.Step();
				devSolver.Step();
			}

			la::Matrix<double, hostProv> devU(24, 24);
			la::Matrix<double, hostProv> devV(24, 24);
			EXPECT_EQ(cudaMemcpy2D(devU.Data(), devU.LeadingDimension() * sizeof(double), devSolver.U().Data(),
								 devSolver.U().LeadingDimension() * sizeof(double), 24 * sizeof(double), 24, cudaMemcpyDeviceToHost),
					  cudaSuccess);
			EXPECT_EQ(cudaMemcpy2D(devV.Data(), devV.LeadingDimension() * sizeof(double), devSolver.V().Data(),
								 devSolver.V().LeadingDimension() * sizeof(double), 24 * sizeof(double), 24, cudaMemcpyDeviceToHost),
					  cudaSuccess);

			EXPECT_LT(pde::LInfError(hostSolver.U(), devU), 1e-9);
			EXPECT_LT(pde::LInfError(hostSolver.V(), devV), 1e-9);
		}
	}
#endif
}	 // namespace
