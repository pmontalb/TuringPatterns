#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <utility>

namespace tp
{
	enum class ModelKind : std::size_t
	{
		GrayScott = 0,
		Brusselator = 1,
		Schnakenberg = 2,
		Thomas = 3,
		FitzHughNagumo = 4,
		GiererMeinhardt = 5,
		LengyelEpstein = 6,
		Bvam = 7,
		Barkley = 8,
		Oregonator = 9,
		Klausmeier = 10,
		MimuraMurray = 11,
		SwiftHohenberg = 12,
		CahnHilliard = 13
	};

	inline constexpr std::size_t modelCount = 14;

	enum class SeedKind : std::size_t
	{
		RandomEquilibrium = 0,
		CenterPatch = 1,
		MultiPatch = 2,
		SpiralCrossField = 3,
		BandStripes = 4
	};

	enum class IntegratorKind : std::size_t
	{
		ImexAdi = 0,
		Rk4 = 1,
		ExplicitEuler = 2
	};

	enum class BcKind : std::size_t
	{
		Periodic = 0,
		ZeroFlux = 1
	};

	struct ModelParams
	{
		ModelKind kind = ModelKind::GrayScott;
		double du = 0.16;
		double dv = 0.08;
		double advectionX = 0.0; // Used by Klausmeier downhill water runoff (+nu * du/dx)
		double p1 = 0.0367;
		double p2 = 0.0649;
		double p3 = 0.0;
		double p4 = 0.0;
		double gamma = 1.0;
		double dt = 1.0;
		double noiseAmplitude = 0.05;
		double meanBias = 0.0; // Used by Cahn-Hilliard droplet vs bicontinuous phase
		SeedKind seed = SeedKind::MultiPatch;
		IntegratorKind integrator = IntegratorKind::ExplicitEuler;
		BcKind bc = BcKind::Periodic;
		bool displayV = false; // Whether to visualize v (biomass/inhibitor) instead of u
	};

	struct ModelMeta
	{
		std::string_view name;
		std::string_view citation;
		std::string_view biology;
		std::string_view p1Label;
		std::string_view p2Label;
		std::string_view p3Label;
		std::string_view p4Label;
		bool singleField;
		bool fourthOrder;
		bool hasAdvection;
	};

	[[nodiscard]] inline constexpr ModelMeta GetModelMeta(const ModelKind kind) noexcept
	{
		switch (kind)
		{
			case ModelKind::GrayScott:
				return { "Gray-Scott", "Pearson (1993)", "Autocatalytic mitosis, coral, labyrinths, solitons", "Feed F", "Kill k", "", "", false, false, false };
			case ModelKind::Brusselator:
				return { "Brusselator", "Prigogine & Lefever (1968)", "Trimolecular chemical Turing spots & stripes", "A", "B", "", "", false, false, false };
			case ModelKind::Schnakenberg:
				return { "Schnakenberg", "Schnakenberg (1979)", "Glycolysis & activator-depleted morphogenesis", "a", "b", "", "", false, false, false };
			case ModelKind::Thomas:
				return { "Thomas", "Thomas (1975) / Murray", "Substrate-inhibited enzyme & mammalian coat patterns", "a", "b", "rho", "K", false, false, false };
			case ModelKind::FitzHughNagumo:
				return { "FitzHugh-Nagumo", "FitzHugh (1961) / Nagumo (1962)", "Excitable nerve/cardiac media & labyrinths", "a (bias)", "b (decay)", "eps", "", false, false, false };
			case ModelKind::GiererMeinhardt:
				return { "Gierer-Meinhardt", "Gierer & Meinhardt (1972)", "Hydra morphogenesis, leopard spots & jaguar rosettes", "mu_u", "mu_v", "kappa (sat)", "rho_u", false, false, false };
			case ModelKind::LengyelEpstein:
				return { "Lengyel-Epstein (CIMA)", "Lengyel & Epstein (1991)", "First experimental chemical Turing pattern (CIMA gel)", "a", "b", "sigma", "", false, false, false };
			case ModelKind::Bvam:
				return { "BVAM (Fish Skin)", "Barrio-Varea-Aragon-Maini (1999)", "Angelfish, zebrafish & pufferfish skin patterns", "a", "b", "C (quad)", "h", false, false, false };
			case ModelKind::Barkley:
				return { "Barkley (Cardiac)", "Barkley (1991)", "Excitable cardiac tissue & Archimedean spiral waves", "a", "b", "eps", "", false, false, false };
			case ModelKind::Oregonator:
				return { "Oregonator (BZ)", "Field-Koros-Noyes (1974)", "Belousov-Zhabotinsky chemical spirals & target waves", "eps", "f", "q", "", false, false, false };
			case ModelKind::Klausmeier:
				return { "Klausmeier (Vegetation)", "Klausmeier (1999)", "Semi-arid tiger bush (slope) & fairy circles", "Rainfall a", "Mortality m", "", "", false, false, true };
			case ModelKind::MimuraMurray:
				return { "Mimura-Murray (Ecology)", "Mimura & Murray (1978)", "Spatial prey-predator patchiness & plankton blooms", "a", "b", "c", "d", false, false, false };
			case ModelKind::SwiftHohenberg:
				return { "Swift-Hohenberg", "Swift & Hohenberg (1977)", "Dermal/fingerprint ridges & hexagonal buckling", "Control r", "Quad g", "Wavenum k0", "", true, true, false };
			case ModelKind::CahnHilliard:
			default:
				return { "Cahn-Hilliard", "Cahn & Hilliard (1958)", "Membrane lipid rafts, condensates & mussel beds", "Mobility M", "Interface eps", "", "", true, true, false };
		}
	}

	// Returns the homogeneous steady state (u*, v*) for seeding Turing instability.
	[[nodiscard]] inline std::pair<double, double> ComputeSteadyState(const ModelParams& p) noexcept
	{
		switch (p.kind)
		{
			case ModelKind::GrayScott: return { 1.0, 0.0 };
			case ModelKind::Brusselator:
			{
				const double a = std::max(0.05, p.p1);
				return { a, p.p2 / a };
			}
			case ModelKind::Schnakenberg:
			{
				const double s = std::max(0.05, p.p1 + p.p2);
				return { s, p.p2 / (s * s) };
			}
			case ModelKind::Thomas:
			{
				constexpr double alpha = 1.5;
				const double rho = (p.p3 > 0.0) ? p.p3 : 13.0;
				const double kVal = (p.p4 > 0.0) ? p.p4 : 0.05;
				const auto f = [&](const double v) noexcept
				{
					const double u = p.p1 - alpha * (p.p2 - v);
					const double denom = std::max(1e-6, 1.0 + u + kVal * u * u);
					const double h = rho * u * v / denom;
					return h - (p.p1 - u);
				};
				double lo = 0.0;
				double hi = 150.0;
				double fLo = f(lo);
				for (int it = 0; it < 64; ++it)
				{
					const double mid = 0.5 * (lo + hi);
					const double fMid = f(mid);
					if (std::abs(fMid) < 1e-10)
					{
						lo = mid;
						hi = mid;
						break;
					}
					if ((fLo > 0.0) == (fMid > 0.0))
					{
						lo = mid;
						fLo = fMid;
					}
					else
					{
						hi = mid;
					}
				}
				const double v0 = 0.5 * (lo + hi);
				const double u0 = p.p1 - alpha * (p.p2 - v0);
				return { u0, v0 };
			}
			case ModelKind::FitzHughNagumo: return { 0.0, 0.0 };
			case ModelKind::GiererMeinhardt:
			{
				const double muU = std::max(0.05, p.p1);
				const double muV = std::max(0.05, p.p2);
				const double kappa = std::max(0.0, p.p3);
				const double rhoU = p.p4;
				// Fixed-point iteration for u* = (rho_u + mu_v / (1 + kappa * u*^2)) / mu_u
				double u0 = muV / muU;
				for (int it = 0; it < 32; ++it)
					u0 = (rhoU + muV / (1.0 + kappa * u0 * u0)) / muU;
				const double v0 = (u0 * u0) / muV;
				return { u0, v0 };
			}
			case ModelKind::LengyelEpstein:
			{
				const double u0 = p.p1 / 5.0;
				return { u0, 1.0 + u0 * u0 };
			}
			case ModelKind::Bvam: return { 0.0, 0.0 };
			case ModelKind::Barkley: return { 0.0, 0.0 };
			case ModelKind::Oregonator:
			{
				const double q = std::max(1e-6, p.p3);
				return { q, q };
			}
			case ModelKind::Klausmeier:
			{
				const double a = p.p1;
				const double m = std::max(0.05, p.p2);
				const double disc = a * a - 4.0 * m * m;
				if (disc > 0.0)
				{
					const double v0 = (a + std::sqrt(disc)) / (2.0 * m);
					const double u0 = m / v0;
					return { u0, v0 };
				}
				return { a, 0.5 };
			}
			case ModelKind::MimuraMurray:
			{
				// v* = (u* - 1) / d; solve u*^2 + (c/d - b)*u* - (a + c/d) = 0
				const double a = p.p1;
				const double b = p.p2;
				const double c = std::max(0.1, p.p3);
				const double d = std::max(0.05, p.p4);
				const double B = c / d - b;
				const double C = -(a + c / d);
				const double disc = std::max(0.0, B * B - 4.0 * C);
				const double u0 = 0.5 * (-B + std::sqrt(disc));
				const double v0 = std::max(0.1, (u0 - 1.0) / d);
				return { u0, v0 };
			}
			case ModelKind::SwiftHohenberg: return { 0.0, 0.0 };
			case ModelKind::CahnHilliard:
			default: return { p.meanBias, 0.0 };
		}
	}

	// Evaluates the local reaction terms (f(u, v), g(u, v)) for 2nd-order reaction-diffusion models.
	[[nodiscard]] inline std::pair<double, double> EvalReaction(const ModelParams& p, const double u, const double v) noexcept
	{
		switch (p.kind)
		{
			case ModelKind::GrayScott:
			{
				const double uv2 = u * v * v;
				return { -uv2 + p.p1 * (1.0 - u), uv2 - (p.p1 + p.p2) * v };
			}
			case ModelKind::Brusselator:
			{
				const double u2v = u * u * v;
				return { p.gamma * (p.p1 - (p.p2 + 1.0) * u + u2v), p.gamma * (p.p2 * u - u2v) };
			}
			case ModelKind::Schnakenberg:
			{
				const double u2v = u * u * v;
				return { p.gamma * (p.p1 - u + u2v), p.gamma * (p.p2 - u2v) };
			}
			case ModelKind::Thomas:
			{
				constexpr double alpha = 1.5;
				const double rho = (p.p3 > 0.0) ? p.p3 : 13.0;
				const double kVal = (p.p4 > 0.0) ? p.p4 : 0.05;
				const double uPos = std::max(0.0, u);
				const double h = rho * uPos * v / (1.0 + uPos + kVal * uPos * uPos);
				return { p.gamma * (p.p1 - u - h), p.gamma * (alpha * (p.p2 - v) - h) };
			}
			case ModelKind::FitzHughNagumo:
			{
				const double fu = u * (1.0 - u * u) - v + p.p1;
				const double gv = p.p3 * (u - p.p2 * v);
				return { p.gamma * fu, p.gamma * gv };
			}
			case ModelKind::GiererMeinhardt:
			{
				const double uPos = std::max(0.0, u);
				const double vSafe = std::max(1e-4, v);
				const double u2 = uPos * uPos;
				const double fu = u2 / (vSafe * (1.0 + p.p3 * u2)) + p.p4 - p.p1 * uPos;
				const double gv = u2 - p.p2 * vSafe;
				return { p.gamma * fu, p.gamma * gv };
			}
			case ModelKind::LengyelEpstein:
			{
				const double frac = (u * v) / (1.0 + u * u);
				const double fu = p.p1 - u - 4.0 * frac;
				const double gv = p.p3 * p.p2 * (u - frac);
				return { p.gamma * fu, p.gamma * gv };
			}
			case ModelKind::Bvam:
			{
				const double quad = p.p3 * u * v;
				const double cub = u * v * v;
				const double fu = u + p.p1 * v - quad - cub;
				const double gv = p.p4 * v + p.p2 * u + quad + cub;
				return { p.gamma * fu, p.gamma * gv };
			}
			case ModelKind::Barkley:
			{
				const double invEps = 1.0 / std::max(1e-4, p.p3);
				const double thresh = (v + p.p2) / std::max(1e-4, p.p1);
				return { invEps * u * (1.0 - u) * (u - thresh), u - v };
			}
			case ModelKind::Oregonator:
			{
				const double invEps = 1.0 / std::max(1e-4, p.p1);
				const double uPos = std::max(0.0, u);
				const double q = std::max(1e-6, p.p3);
				const double fu = invEps * (uPos * (1.0 - uPos) - p.p2 * v * (uPos - q) / (uPos + q));
				return { fu, uPos - v };
			}
			case ModelKind::Klausmeier:
			{
				const double uPos = std::max(0.0, u);
				const double vPos = std::max(0.0, v);
				const double uv2 = uPos * vPos * vPos;
				return { p.gamma * (p.p1 - uPos - uv2), p.gamma * (uv2 - p.p2 * vPos) };
			}
			case ModelKind::MimuraMurray:
			{
				const double uPos = std::max(0.0, u);
				const double vPos = std::max(0.0, v);
				const double c = std::max(0.1, p.p3);
				const double fu = ((p.p1 + p.p2 * uPos - uPos * uPos) / c - vPos) * uPos;
				const double gv = (uPos - (1.0 + p.p4 * vPos)) * vPos;
				return { p.gamma * fu, p.gamma * gv };
			}
			default: return { 0.0, 0.0 };
		}
	}
}	 // namespace tp
