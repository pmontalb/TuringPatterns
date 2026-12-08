#include "ReactionKernels.h"

#include <cuda_runtime.h>

#include <cmath>

namespace tp::device::kernel
{
	namespace
	{
		template<typename RealT>
		__device__ __forceinline__ void EvalReactionDevice(const ModelParams& p, const RealT u, const RealT v, RealT& fu, RealT& gv) noexcept
		{
			const RealT p1 = static_cast<RealT>(p.p1);
			const RealT p2 = static_cast<RealT>(p.p2);
			const RealT p3 = static_cast<RealT>(p.p3);
			const RealT p4 = static_cast<RealT>(p.p4);
			const RealT gamma = static_cast<RealT>(p.gamma);

			switch (p.kind)
			{
				case ModelKind::GrayScott:
				{
					const RealT uv2 = u * v * v;
					fu = -uv2 + p1 * (1 - u);
					gv = uv2 - (p1 + p2) * v;
					return;
				}
				case ModelKind::Brusselator:
				{
					const RealT u2v = u * u * v;
					fu = gamma * (p1 - (p2 + 1) * u + u2v);
					gv = gamma * (p2 * u - u2v);
					return;
				}
				case ModelKind::Schnakenberg:
				{
					const RealT u2v = u * u * v;
					fu = gamma * (p1 - u + u2v);
					gv = gamma * (p2 - u2v);
					return;
				}
				case ModelKind::Thomas:
				{
					constexpr RealT alpha = RealT { 1.5 };
					const RealT rho = (p3 > 0) ? p3 : static_cast<RealT>(13);
					const RealT kVal = (p4 > 0) ? p4 : RealT { 0.05 };
					const RealT uPos = (u > 0) ? u : 0;
					const RealT h = rho * uPos * v / (1 + uPos + kVal * uPos * uPos);
					fu = gamma * (p1 - u - h);
					gv = gamma * (alpha * (p2 - v) - h);
					return;
				}
				case ModelKind::FitzHughNagumo:
					fu = gamma * (u * (1 - u * u) - v + p1);
					gv = gamma * p3 * (u - p2 * v);
					return;
				case ModelKind::GiererMeinhardt:
				{
					const RealT uPos = (u > 0) ? u : 0;
					const RealT vSafe = (v > static_cast<RealT>(1e-4)) ? v : static_cast<RealT>(1e-4);
					const RealT u2 = uPos * uPos;
					fu = gamma * (u2 / (vSafe * (1 + p3 * u2)) + p4 - p1 * uPos);
					gv = gamma * (u2 - p2 * vSafe);
					return;
				}
				case ModelKind::LengyelEpstein:
				{
					const RealT frac = (u * v) / (1 + u * u);
					fu = gamma * (p1 - u - 4 * frac);
					gv = gamma * p3 * p2 * (u - frac);
					return;
				}
				case ModelKind::Bvam:
				{
					const RealT quad = p3 * u * v;
					const RealT cub = u * v * v;
					fu = gamma * (u + p1 * v - quad - cub);
					gv = gamma * (p4 * v + p2 * u + quad + cub);
					return;
				}
				case ModelKind::Barkley:
				{
					const RealT eps = (p3 > static_cast<RealT>(1e-4)) ? p3 : static_cast<RealT>(1e-4);
					const RealT a = (p1 > static_cast<RealT>(1e-4)) ? p1 : static_cast<RealT>(1e-4);
					fu = (1 / eps) * u * (1 - u) * (u - (v + p2) / a);
					gv = u - v;
					return;
				}
				case ModelKind::Oregonator:
				{
					const RealT eps = (p1 > static_cast<RealT>(1e-4)) ? p1 : static_cast<RealT>(1e-4);
					const RealT uPos = (u > 0) ? u : 0;
					const RealT q = (p3 > static_cast<RealT>(1e-6)) ? p3 : static_cast<RealT>(1e-6);
					fu = (1 / eps) * (uPos * (1 - uPos) - p2 * v * (uPos - q) / (uPos + q));
					gv = uPos - v;
					return;
				}
				case ModelKind::Klausmeier:
				{
					const RealT uPos = (u > 0) ? u : 0;
					const RealT vPos = (v > 0) ? v : 0;
					const RealT uv2 = uPos * vPos * vPos;
					fu = gamma * (p1 - uPos - uv2);
					gv = gamma * (uv2 - p2 * vPos);
					return;
				}
				case ModelKind::MimuraMurray:
				{
					const RealT uPos = (u > 0) ? u : 0;
					const RealT vPos = (v > 0) ? v : 0;
					const RealT c = (p3 > RealT { 0.1 }) ? p3 : RealT { 0.1 };
					fu = gamma * (((p1 + p2 * uPos - uPos * uPos) / c - vPos) * uPos);
					gv = gamma * ((uPos - (1 + p4 * vPos)) * vPos);
					return;
				}
				default:
					fu = 0;
					gv = 0;
					return;
			}
		}

		template<typename RealT>
		__global__ void AddReactionKernel(RealT* const __restrict__ outU, RealT* const __restrict__ outV, const RealT* const __restrict__ inU,
										  const RealT* const __restrict__ inV, const std::size_t n, const ModelParams params, const RealT scale)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i < n)
			{
				const RealT u0 = inU[i];
				const RealT v0 = inV[i];
				RealT f1 = 0;
				RealT g1 = 0;
				EvalReactionDevice(params, u0, v0, f1, g1);
				RealT f2 = 0;
				RealT g2 = 0;
				EvalReactionDevice(params, u0 + RealT { 0.5 } * scale * f1, v0 + RealT { 0.5 } * scale * g1, f2, g2);
				outU[i] = u0 + scale * f2;
				outV[i] = v0 + scale * g2;
			}
		}

		template<typename RealT>
		__global__ void SwiftHohenbergKernel(RealT* const __restrict__ outU, const RealT* const __restrict__ inU, const RealT* const __restrict__ lapU,
											 const std::size_t n, const RealT r, const RealT g, const RealT k0)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i < n)
			{
				const RealT k02 = k0 * k0;
				const RealT k04 = k02 * k02;
				const RealT u = inU[i];
				outU[i] += (r - k04) * u - 2 * k02 * lapU[i] + g * u * u - u * u * u;
			}
		}

		template<typename RealT>
		__global__ void CahnHilliardMuKernel(RealT* const __restrict__ mu, const RealT* const __restrict__ inU, const std::size_t n)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i < n)
			{
				const RealT u = inU[i];
				mu[i] += u * u * u - u;
			}
		}
	}	 // namespace

	template<typename RealT>
	void AddReaction2Species(RealT* const __restrict outU, RealT* const __restrict outV, const RealT* const __restrict inU, const RealT* const __restrict inV,
							 const std::size_t n, const ModelParams& params, const RealT scale) noexcept
	{
		static_assert(std::floating_point<RealT>);
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((n + block - 1) / block);
		AddReactionKernel<RealT><<<grid, block>>>(outU, outV, inU, inV, n, params, scale);
	}

	template<typename RealT>
	void ApplySwiftHohenbergNonlin(RealT* const __restrict outU, const RealT* const __restrict inU, const RealT* const __restrict lapU, const std::size_t n,
								   const RealT r, const RealT g, const RealT k0) noexcept
	{
		static_assert(std::floating_point<RealT>);
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((n + block - 1) / block);
		SwiftHohenbergKernel<RealT><<<grid, block>>>(outU, inU, lapU, n, r, g, k0);
	}

	template<typename RealT>
	void AddCahnHilliardChemicalPotential(RealT* const __restrict mu, const RealT* const __restrict inU, const std::size_t n) noexcept
	{
		static_assert(std::floating_point<RealT>);
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((n + block - 1) / block);
		CahnHilliardMuKernel<RealT><<<grid, block>>>(mu, inU, n);
	}

	template void AddReaction2Species<float>(float* const __restrict, float* const __restrict, const float* const __restrict, const float* const __restrict, std::size_t,
											 const ModelParams&, float) noexcept;
	template void AddReaction2Species<double>(double* const __restrict, double* const __restrict, const double* const __restrict, const double* const __restrict,
											  std::size_t, const ModelParams&, double) noexcept;

	template void ApplySwiftHohenbergNonlin<float>(float* const __restrict, const float* const __restrict, const float* const __restrict, std::size_t, float, float,
												   float) noexcept;
	template void ApplySwiftHohenbergNonlin<double>(double* const __restrict, const double* const __restrict, const double* const __restrict, std::size_t, double, double,
													double) noexcept;

	template void AddCahnHilliardChemicalPotential<float>(float* const __restrict, const float* const __restrict, std::size_t) noexcept;
	template void AddCahnHilliardChemicalPotential<double>(double* const __restrict, const double* const __restrict, std::size_t) noexcept;
}	 // namespace tp::device::kernel
