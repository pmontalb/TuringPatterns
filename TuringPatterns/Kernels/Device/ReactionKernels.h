#pragma once

#include "TuringPatterns/Models.h"

#include <concepts>
#include <cstddef>

#ifdef TP_USE_CUDA

namespace tp::device::kernel
{
	template<std::floating_point RealT>
	void AddReaction2Species(RealT* const __restrict outU, RealT* const __restrict outV, const RealT* const __restrict inU, const RealT* const __restrict inV,
							 std::size_t n, const ModelParams& params, RealT scale) noexcept;

	template<std::floating_point RealT>
	void ApplySwiftHohenbergNonlin(RealT* const __restrict outU, const RealT* const __restrict inU, const RealT* const __restrict lapU, std::size_t n, RealT r, RealT g,
								   RealT k0) noexcept;

	template<std::floating_point RealT>
	void AddCahnHilliardChemicalPotential(RealT* const __restrict mu, const RealT* const __restrict inU, std::size_t n) noexcept;

	extern template void AddReaction2Species<float>(float* const __restrict, float* const __restrict, const float* const __restrict, const float* const __restrict,
													std::size_t, const ModelParams&, float) noexcept;
	extern template void AddReaction2Species<double>(double* const __restrict, double* const __restrict, const double* const __restrict, const double* const __restrict,
													 std::size_t, const ModelParams&, double) noexcept;

	extern template void ApplySwiftHohenbergNonlin<float>(float* const __restrict, const float* const __restrict, const float* const __restrict, std::size_t, float,
														  float, float) noexcept;
	extern template void ApplySwiftHohenbergNonlin<double>(double* const __restrict, const double* const __restrict, const double* const __restrict, std::size_t, double,
														   double, double) noexcept;

	extern template void AddCahnHilliardChemicalPotential<float>(float* const __restrict, const float* const __restrict, std::size_t) noexcept;
	extern template void AddCahnHilliardChemicalPotential<double>(double* const __restrict, const double* const __restrict, std::size_t) noexcept;
}	 // namespace tp::device::kernel

#endif
