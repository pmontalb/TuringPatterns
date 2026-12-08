#pragma once

#include "Kernels/Device/ReactionKernels.h"

#ifdef TP_USE_CUDA
	#include <cuda_runtime.h>
#endif
#include "Models.h"

#include <LinearAlgebra.h>
#include <PdeSolver/PdeSolver.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

namespace tp
{
	// Custom 4th-order single-field PDE problem (Swift-Hohenberg / Cahn-Hilliard) conforming to pde::Solver's Problem concept.
	template<std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	struct FourthOrderPatternPde
	{
		using RealType = RealT;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::MemoryDomain provider = DomainT;
		static constexpr std::size_t timeOrder = 1;

		pde::Grid<DimT, RealT> grid {};
		pde::BoundarySet<DimT, RealT> bc = pde::BoundarySet<DimT, RealT>::Periodic();
		ModelParams params {};
	};

	template<typename SpaceSchemeT, std::size_t DimT, std::floating_point RealT, la::MemoryDomain DomainT>
	inline void EvaluateRhs(auto&& rhs, const auto& u, const FourthOrderPatternPde<DimT, RealT, DomainT>& problem,
							pde::SpatialScratch<DimT, RealT, DomainT>& scratch) noexcept
	{
		auto lapBuf = pde::MakeZeroField<DomainT>(problem.grid);
		auto flatOut = pde::AsFlatVectorView<DimT, RealT, DomainT>(rhs);
		const auto flatIn = pde::AsConstFlatVectorView<DimT, RealT, DomainT>(u);
		const std::size_t total = flatIn.Size();

		if (problem.params.kind == ModelKind::SwiftHohenberg)
		{
			const RealT r = static_cast<RealT>(problem.params.p1);
			const RealT g = static_cast<RealT>(problem.params.p2);
			const RealT k0 = static_cast<RealT>(problem.params.p3);
			pde::EvaluateDiffusionRhs<pde::Central2, false>(lapBuf, u, problem.grid, static_cast<RealT>(1), problem.bc, scratch);
			pde::EvaluateDiffusionRhs<pde::Central2, false>(rhs, lapBuf, problem.grid, static_cast<RealT>(-1), problem.bc, scratch);
			if constexpr (la::OnHost<DomainT>())
			{
				const RealT k02 = k0 * k0;
				const RealT k04 = k02 * k02;
				const auto flatLap = pde::AsConstFlatVectorView<DimT, RealT, DomainT>(lapBuf);
				for (std::size_t i = 0; i < total; ++i)
				{
					const RealT ui = flatIn[i];
					flatOut[i] += (r - k04) * ui - 2 * k02 * flatLap[i] + g * ui * ui - ui * ui * ui;
				}
			}
			else
			{
#ifdef TP_USE_CUDA
				device::kernel::ApplySwiftHohenbergNonlin<RealT>(rhs.Data(), u.Data(), lapBuf.Data(), total, r, g, k0);
#endif
			}
		}
		else
		{
			const RealT mobility = static_cast<RealT>(problem.params.p1);
			const RealT eps = static_cast<RealT>(problem.params.p2);
			pde::EvaluateDiffusionRhs<pde::Central2, false>(lapBuf, u, problem.grid, -(eps * eps), problem.bc, scratch);
			if constexpr (la::OnHost<DomainT>())
			{
				auto flatMu = pde::AsFlatVectorView<DimT, RealT, DomainT>(lapBuf);
				for (std::size_t i = 0; i < total; ++i)
				{
					const RealT ui = flatIn[i];
					flatMu[i] += ui * ui * ui - ui;
				}
			}
			else
			{
#ifdef TP_USE_CUDA
				device::kernel::AddCahnHilliardChemicalPotential<RealT>(lapBuf.Data(), u.Data(), total);
#endif
			}
			pde::EvaluateDiffusionRhs<pde::Central2, false>(rhs, lapBuf, problem.grid, mobility, problem.bc, scratch);
		}
	}

	// Unified 2D / 3D Reaction-Diffusion & 4th-Order Pattern Solver.
	// Delegates 100% of diffusion, advection, ADI, RK4, and Explicit Euler PDE stepping directly to pde::Solver
	// from PdeFiniteDifferenceSolver via Strang operator splitting (reaction/2 -> pde::Solver -> reaction/2).
	template<std::size_t DimT, std::floating_point RealT = double, la::MemoryDomain DomainT = la::defaultMemoryDomain>
		requires (DimT == 2 || DimT == 3)
	class ReactionDiffusionSolver
	{
	public:
		using RealType = RealT;
		static constexpr std::size_t dimensions = DimT;
		static constexpr la::MemoryDomain provider = DomainT;
		using Field = pde::FieldStorageT<DimT, RealT, DomainT>;
		using HostField = pde::FieldStorageT<DimT, RealT, la::host::defaultHostDomain>;

		using AdvDiffPdeT = pde::AdvectionDiffusionPde<DimT, RealT, DomainT>;
		using ParabolicPdeT = pde::ParabolicPde<DimT, RealT, DomainT>;
		using FourthPdeT = FourthOrderPatternPde<DimT, RealT, DomainT>;
		using AdvDiffSpaceT = pde::SplitSpaceScheme<pde::Upwind1, pde::Central2>;

		void Initialize(const ModelParams& params, const std::array<std::size_t, DimT>& counts, const std::uint64_t seedVal = 42)
		{
			_params = params;
			_counts = counts;
			_time = 0;
			_steps = 0;

			std::array<pde::AxisSpec<RealT>, DimT> axes {};
			for (std::size_t d = 0; d < DimT; ++d)
				axes[d] = { .min = 0, .max = static_cast<RealT>(counts[d]), .count = counts[d] };

			if (params.bc == BcKind::Periodic)
			{
				_grid = pde::Grid<DimT, RealT>::Periodic(axes);
				_bc = pde::BoundarySet<DimT, RealT>::Periodic();
			}
			else
			{
				for (std::size_t d = 0; d < DimT; ++d)
					axes[d].max = static_cast<RealT>(counts[d] - 1);
				_grid = pde::Grid<DimT, RealT>::Uniform(axes);
				_bc = pde::BoundarySet<DimT, RealT>::All(pde::BoundaryCondition<RealT>::Neumann(0));
			}

			_u = pde::MakeZeroField<DomainT>(_grid);
			_v = pde::MakeZeroField<DomainT>(_grid);
			SeedFields(seedVal);
			RebuildPdeSolvers();
		}

		void SetParams(const ModelParams& params)
		{
			const bool pdeChanged = (params.kind != _params.kind || params.integrator != _params.integrator || params.bc != _params.bc
									 || std::abs(params.du - _params.du) > 1e-15 || std::abs(params.dv - _params.dv) > 1e-15
									 || std::abs(params.advectionX - _params.advectionX) > 1e-15
									 || (GetModelMeta(params.kind).fourthOrder
										 && (std::abs(params.p1 - _params.p1) > 1e-15 || std::abs(params.p2 - _params.p2) > 1e-15
											 || std::abs(params.p3 - _params.p3) > 1e-15)));
			_params = params;
			if (pdeChanged)
				RebuildPdeSolvers();
		}

		void Step()
		{
			const RealT dt = static_cast<RealT>(_params.dt);
			const auto meta = GetModelMeta(_params.kind);

			if (meta.fourthOrder)
			{
				_fourthSolver->Step(_u, dt);
			}
			else
			{
				// Strang operator splitting: Reaction(dt/2) -> pde::Solver Diffusion/Advection(dt) -> Reaction(dt/2)
				StepLocalReaction(RealT { 0.5 } * dt);
				StepTransportU(dt);
				if (!meta.singleField)
					StepTransportV(dt);
				StepLocalReaction(RealT { 0.5 } * dt);
			}

			_time += dt;
			++_steps;
		}

		void PerturbCenter(const double radiusFrac = 0.08, const double strength = 0.5) noexcept
		{
			if constexpr (la::OnHost<DomainT>() && DimT == 2)
			{
				auto flatU = pde::AsFlatVectorView<DimT, RealT, DomainT>(_u);
				auto flatV = pde::AsFlatVectorView<DimT, RealT, DomainT>(_v);
				const std::size_t nx = _counts[0];
				const std::size_t ny = _counts[1];
				const double cx = 0.5 * static_cast<double>(nx);
				const double cy = 0.5 * static_cast<double>(ny);
				const double r2 = std::pow(radiusFrac * static_cast<double>(std::min(nx, ny)), 2.0);
				for (std::size_t j = 0; j < ny; ++j)
				{
					for (std::size_t i = 0; i < nx; ++i)
					{
						const double dx = static_cast<double>(i) - cx;
						const double dy = static_cast<double>(j) - cy;
						if (dx * dx + dy * dy <= r2)
						{
							const std::size_t idx = i + j * nx;
							if (_params.kind == ModelKind::GrayScott)
							{
								flatU[idx] = RealT { 0.5 };
								flatV[idx] = RealT { 0.25 };
							}
							else
							{
								flatU[idx] += static_cast<RealT>(strength);
							}
						}
					}
				}
			}
		}

		[[nodiscard]] const Field& U() const noexcept { return _u; }
		[[nodiscard]] const Field& V() const noexcept { return _v; }
		[[nodiscard]] const Field& DisplayField() const noexcept { return _params.displayV ? _v : _u; }
		[[nodiscard]] const ModelParams& Params() const noexcept { return _params; }
		[[nodiscard]] const pde::Grid<DimT, RealT>& Grid() const noexcept { return _grid; }
		[[nodiscard]] RealT Time() const noexcept { return _time; }
		[[nodiscard]] std::size_t Steps() const noexcept { return _steps; }

	private:
		void RebuildPdeSolvers()
		{
			_fourthSolver.reset();
			_adiAdvDiffU.reset();
			_rk4AdvDiffU.reset();
			_eulerAdvDiffU.reset();
			_adiDiffV.reset();
			_rk4DiffV.reset();
			_eulerDiffV.reset();

			const auto meta = GetModelMeta(_params.kind);
			if (meta.fourthOrder)
			{
				const FourthPdeT prob { .grid = _grid, .bc = _bc, .params = _params };
				_fourthSolver = std::make_unique<pde::Solver<FourthPdeT, pde::Central2, pde::Rk4>>(prob);
				return;
			}

			std::array<RealT, DimT> velU {};
			if (meta.hasAdvection)
				velU[0] = static_cast<RealT>(-_params.advectionX);

			if (_params.du > 0.0 || (meta.hasAdvection && std::abs(_params.advectionX) > 1e-12))
			{
				const AdvDiffPdeT probU { .grid = _grid, .velocity = velU, .diffusion = static_cast<RealT>(_params.du), .bc = _bc };
				if (_params.integrator == IntegratorKind::ImexAdi)
					_adiAdvDiffU = std::make_unique<pde::Solver<AdvDiffPdeT, AdvDiffSpaceT, pde::HundsdorferVerwerAdi>>(probU);
				else if (_params.integrator == IntegratorKind::Rk4)
					_rk4AdvDiffU = std::make_unique<pde::Solver<AdvDiffPdeT, AdvDiffSpaceT, pde::Rk4>>(probU);
				else
					_eulerAdvDiffU = std::make_unique<pde::Solver<AdvDiffPdeT, AdvDiffSpaceT, pde::ExplicitEuler>>(probU);
			}

			if (!meta.singleField && _params.dv > 0.0)
			{
				const ParabolicPdeT probV { .grid = _grid, .diffusion = static_cast<RealT>(_params.dv), .bc = _bc };
				if (_params.integrator == IntegratorKind::ImexAdi)
					_adiDiffV = std::make_unique<pde::Solver<ParabolicPdeT, pde::Central2, pde::HundsdorferVerwerAdi>>(probV);
				else if (_params.integrator == IntegratorKind::Rk4)
					_rk4DiffV = std::make_unique<pde::Solver<ParabolicPdeT, pde::Central2, pde::Rk4>>(probV);
				else
					_eulerDiffV = std::make_unique<pde::Solver<ParabolicPdeT, pde::Central2, pde::ExplicitEuler>>(probV);
			}
		}

		void StepTransportU(const RealT dt) noexcept
		{
			if (_adiAdvDiffU)
				_adiAdvDiffU->Step(_u, dt);
			else if (_rk4AdvDiffU)
				_rk4AdvDiffU->Step(_u, dt);
			else if (_eulerAdvDiffU)
				_eulerAdvDiffU->Step(_u, dt);
		}

		void StepTransportV(const RealT dt) noexcept
		{
			if (_adiDiffV)
				_adiDiffV->Step(_v, dt);
			else if (_rk4DiffV)
				_rk4DiffV->Step(_v, dt);
			else if (_eulerDiffV)
				_eulerDiffV->Step(_v, dt);
		}

		void StepLocalReaction(const RealT dt) noexcept
		{
			auto flatU = pde::AsFlatVectorView<DimT, RealT, DomainT>(_u);
			auto flatV = pde::AsFlatVectorView<DimT, RealT, DomainT>(_v);
			const std::size_t total = flatU.Size();

			if constexpr (la::OnHost<DomainT>())
			{
				const double h = static_cast<double>(dt);
				for (std::size_t i = 0; i < total; ++i)
				{
					const double u0 = static_cast<double>(flatU[i]);
					const double v0 = static_cast<double>(flatV[i]);
					const auto [f1, g1] = EvalReaction(_params, u0, v0);
					const auto [f2, g2] = EvalReaction(_params, u0 + 0.5 * h * f1, v0 + 0.5 * h * g1);
					flatU[i] = static_cast<RealT>(u0 + h * f2);
					flatV[i] = static_cast<RealT>(v0 + h * g2);
				}
			}
			else
			{
#ifdef TP_USE_CUDA
				device::kernel::AddReaction2Species<RealT>(_u.Data(), _v.Data(), _u.Data(), _v.Data(), total, _params, dt);
#endif
			}
		}

		void SeedFields(const std::uint64_t seedVal)
		{
			std::mt19937_64 rng(seedVal);
			std::uniform_real_distribution<double> uni(-1.0, 1.0);
			const auto [uEq, vEq] = ComputeSteadyState(_params);

			HostField hostU = pde::MakeZeroField<la::host::defaultHostDomain>(_grid);
			HostField hostV = pde::MakeZeroField<la::host::defaultHostDomain>(_grid);
			auto flatU = pde::AsFlatVectorView<DimT, RealT, la::host::defaultHostDomain>(hostU);
			auto flatV = pde::AsFlatVectorView<DimT, RealT, la::host::defaultHostDomain>(hostV);
			const std::size_t total = flatU.Size();

			for (std::size_t idx = 0; idx < total; ++idx)
			{
				flatU[idx] = static_cast<RealT>(uEq);
				flatV[idx] = static_cast<RealT>(vEq);
			}

			const auto setAt = [&](const std::size_t idx, const double uVal, const double vVal) noexcept
			{
				flatU[idx] = static_cast<RealT>(uVal);
				flatV[idx] = static_cast<RealT>(vVal);
			};

			if (_params.seed == SeedKind::RandomEquilibrium)
			{
				double meanU = 0.0;
				for (std::size_t idx = 0; idx < total; ++idx)
				{
					const double uVal = uEq + _params.noiseAmplitude * uni(rng);
					const double vVal = vEq + _params.noiseAmplitude * uni(rng);
					setAt(idx, uVal, vVal);
					meanU += uVal;
				}
				if (_params.kind == ModelKind::CahnHilliard)
				{
					const RealT shift = static_cast<RealT>((meanU / static_cast<double>(total)) - uEq);
					for (std::size_t idx = 0; idx < total; ++idx)
						flatU[idx] -= shift;
				}
			}
			else if constexpr (DimT == 2)
			{
				const std::size_t nx = _counts[0];
				const std::size_t ny = _counts[1];
				const double cx = 0.5 * static_cast<double>(nx);
				const double cy = 0.5 * static_cast<double>(ny);

				if (_params.seed == SeedKind::SpiralCrossField)
				{
					for (std::size_t j = 0; j < ny; ++j)
					{
						for (std::size_t i = 0; i < nx; ++i)
						{
							const std::size_t idx = i + j * nx;
							setAt(idx, (i < nx / 2) ? 0.9 : uEq, (j < ny / 2) ? 0.5 : vEq);
						}
					}
				}
				else if (_params.seed == SeedKind::BandStripes)
				{
					for (std::size_t j = 0; j < ny; ++j)
					{
						for (std::size_t i = 0; i < nx; ++i)
						{
							const std::size_t idx = i + j * nx;
							const double wave = std::sin(6.0 * 3.14159265358979323846 * static_cast<double>(i) / static_cast<double>(nx));
							setAt(idx, uEq + _params.noiseAmplitude * (wave + 0.2 * uni(rng)), vEq + _params.noiseAmplitude * uni(rng));
						}
					}
				}
				else
				{
					const auto stampPatch = [&](const double px, const double py, const double rad)
					{
						const double r2 = rad * rad;
						for (std::size_t j = 0; j < ny; ++j)
						{
							for (std::size_t i = 0; i < nx; ++i)
							{
								const double dx = static_cast<double>(i) - px;
								const double dy = static_cast<double>(j) - py;
								if (dx * dx + dy * dy <= r2)
								{
									const std::size_t idx = i + j * nx;
									if (_params.kind == ModelKind::GrayScott)
										setAt(idx, 0.5 + 0.05 * uni(rng), 0.25 + 0.05 * uni(rng));
									else
										setAt(idx, 0.85 + 0.05 * uni(rng), vEq);
								}
							}
						}
					};

					if (_params.seed == SeedKind::CenterPatch)
					{
						stampPatch(cx, cy, std::max(4.0, 0.08 * static_cast<double>(std::min(nx, ny))));
					}
					else
					{
						std::uniform_real_distribution<double> posX(0.15 * static_cast<double>(nx), 0.85 * static_cast<double>(nx));
						std::uniform_real_distribution<double> posY(0.15 * static_cast<double>(ny), 0.85 * static_cast<double>(ny));
						const double rad = std::max(3.0, 0.045 * static_cast<double>(std::min(nx, ny)));
						stampPatch(cx, cy, rad * 1.2);
						for (int k = 0; k < 10; ++k)
							stampPatch(posX(rng), posY(rng), rad);
					}
				}
			}
			else
			{
				const std::size_t nx = _counts[0];
				const std::size_t ny = _counts[1];
				const std::size_t nz = _counts[2];
				const double cx = 0.5 * static_cast<double>(nx);
				const double cy = 0.5 * static_cast<double>(ny);
				const double cz = 0.5 * static_cast<double>(nz);
				const double rad = std::max(2.5, 0.14 * static_cast<double>(std::min({ nx, ny, nz })));
				const double r2 = rad * rad;
				for (std::size_t k = 0; k < nz; ++k)
				{
					for (std::size_t j = 0; j < ny; ++j)
					{
						for (std::size_t i = 0; i < nx; ++i)
						{
							const double dx = static_cast<double>(i) - cx;
							const double dy = static_cast<double>(j) - cy;
							const double dz = static_cast<double>(k) - cz;
							const std::size_t idx = i + j * nx + k * nx * ny;
							if (dx * dx + dy * dy + dz * dz <= r2)
							{
								if (_params.kind == ModelKind::GrayScott)
									setAt(idx, 0.5 + 0.05 * uni(rng), 0.25 + 0.05 * uni(rng));
								else
									setAt(idx, uEq + _params.noiseAmplitude * uni(rng), vEq + _params.noiseAmplitude * uni(rng));
							}
						}
					}
				}
			}

			if constexpr (la::OnHost<DomainT>())
			{
				_u = std::move(hostU);
				_v = std::move(hostV);
			}
			else
			{
#ifdef TP_USE_CUDA
				if constexpr (DimT == 2)
				{
					cudaMemcpy2D(_u.Data(), _u.LeadingDimension() * sizeof(RealT), hostU.Data(), hostU.LeadingDimension() * sizeof(RealT),
								 _counts[0] * sizeof(RealT), _counts[1], cudaMemcpyHostToDevice);
					cudaMemcpy2D(_v.Data(), _v.LeadingDimension() * sizeof(RealT), hostV.Data(), hostV.LeadingDimension() * sizeof(RealT),
								 _counts[0] * sizeof(RealT), _counts[1], cudaMemcpyHostToDevice);
				}
				else
				{
					for (std::size_t s = 0; s < _counts[2]; ++s)
					{
						auto dSliceU = _u.Slice(s);
						const auto hSliceU = hostU.Slice(s);
						cudaMemcpy2D(dSliceU.Data(), dSliceU.LeadingDimension() * sizeof(RealT), hSliceU.Data(),
									 hSliceU.LeadingDimension() * sizeof(RealT), _counts[0] * sizeof(RealT), _counts[1], cudaMemcpyHostToDevice);
						auto dSliceV = _v.Slice(s);
						const auto hSliceV = hostV.Slice(s);
						cudaMemcpy2D(dSliceV.Data(), dSliceV.LeadingDimension() * sizeof(RealT), hSliceV.Data(),
									 hSliceV.LeadingDimension() * sizeof(RealT), _counts[0] * sizeof(RealT), _counts[1], cudaMemcpyHostToDevice);
					}
				}
#endif
			}
		}

		ModelParams _params {};
		std::array<std::size_t, DimT> _counts {};
		pde::Grid<DimT, RealT> _grid {};
		pde::BoundarySet<DimT, RealT> _bc {};

		Field _u {};
		Field _v {};

		std::unique_ptr<pde::Solver<FourthPdeT, pde::Central2, pde::Rk4>> _fourthSolver {};
		std::unique_ptr<pde::Solver<AdvDiffPdeT, AdvDiffSpaceT, pde::HundsdorferVerwerAdi>> _adiAdvDiffU {};
		std::unique_ptr<pde::Solver<AdvDiffPdeT, AdvDiffSpaceT, pde::Rk4>> _rk4AdvDiffU {};
		std::unique_ptr<pde::Solver<AdvDiffPdeT, AdvDiffSpaceT, pde::ExplicitEuler>> _eulerAdvDiffU {};
		std::unique_ptr<pde::Solver<ParabolicPdeT, pde::Central2, pde::HundsdorferVerwerAdi>> _adiDiffV {};
		std::unique_ptr<pde::Solver<ParabolicPdeT, pde::Central2, pde::Rk4>> _rk4DiffV {};
		std::unique_ptr<pde::Solver<ParabolicPdeT, pde::Central2, pde::ExplicitEuler>> _eulerDiffV {};

		RealT _time = 0;
		std::size_t _steps = 0;
	};
}	 // namespace tp
