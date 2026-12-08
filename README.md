# TuringPatterns

A modern C++20 **2D & 3D biomathematical reaction-diffusion and pattern-formation laboratory**, built on [`PdeFiniteDifferenceSolver`](submodules/PdeFiniteDifferenceSolver), [`LinearAlgebra`](submodules/PdeFiniteDifferenceSolver/submodules/LinearAlgebra), and [`ImVis`](submodules/PdeFiniteDifferenceSolver/submodules/imvis).

Implements **14 peer-reviewed biomathematical models** (with **30+ curated biological presets**) using **IMEX-ADI** (unconditionally stable implicit diffusion via tridiagonal ADI sweeps), **RK4**, and **Explicit Euler** time integration.

---

## Visual Gallery (`TuringViewer`)

| Gray-Scott (1993): Coral Growth | Gierer-Meinhardt (1972): Jaguar Rosettes & Stripes |
| :---: | :---: |
| ![Gray-Scott Coral](docs/images/gray_scott_coral.png) | ![Gierer-Meinhardt Rosettes](docs/images/gierer_meinhardt_rosettes.png) |
| *Autocatalytic branching coral morphogenesis (`F=0.0545, k=0.062`).* | *Saturating activator-inhibitor morphogenesis (Hydra & feline coats).* |

| Lengyel-Epstein (1991): CIMA Honeycombs | BVAM (1999): Fish Skin Reticular Webs |
| :---: | :---: |
| ![Lengyel-Epstein CIMA](docs/images/lengyel_epstein_cima.png) | ![BVAM Fish Skin](docs/images/bvam_fish_skin.png) |
| *First experimentally observed chemical Turing pattern (CIMA gel reactor).* | *Quadratic symmetry breaking (`C=+1.5`) modeling pufferfish/zebrafish skin.* |

| Barkley (1991): Cardiac Spiral Wave | Klausmeier (1999): Semi-Arid Tiger Bush |
| :---: | :---: |
| ![Barkley Cardiac Spiral](docs/images/barkley_cardiac_spiral.png) | ![Klausmeier Tiger Bush](docs/images/klausmeier_tiger_bush.png) |
| *Archimedean spiral wave in excitable cardiac tissue.* | *Downhill water runoff advection + diffusion creating migrating uphill vegetation bands.* |

| Swift-Hohenberg (1977): Fingerprint Ridges | 3D Turing Morphogenesis (`Slice3D` & `VolShow`) |
| :---: | :---: |
| ![Swift-Hohenberg Fingerprints](docs/images/swift_hohenberg_fingerprints.png) | ![3D Turing Volume](docs/images/turing_3d_volume.png) |
| *4th-order dermal ridge morphogenesis & buckling labyrinths.* | *3D spinodal/Turing morphogenesis rendered with orthogonal slices and GPU ray-marched volume.* |

### Animated Gallery (All 14 Models + 3D Volume)

| Gray-Scott (Coral) | Brusselator (Spots) | Schnakenberg (Spots) |
| :---: | :---: | :---: |
| ![Gray-Scott Coral GIF](docs/images/gray_scott_coral.gif) | ![Brusselator Spots GIF](docs/images/brusselator_spots.gif) | ![Schnakenberg Spots GIF](docs/images/schnakenberg_spots.gif) |

| Thomas (Spots) | FitzHugh-Nagumo (Labyrinth) | Gierer-Meinhardt (Rosettes) |
| :---: | :---: | :---: |
| ![Thomas Spots GIF](docs/images/thomas_spots.gif) | ![FitzHugh-Nagumo Labyrinth GIF](docs/images/fitzhugh_nagumo_labyrinth.gif) | ![Gierer-Meinhardt Rosettes GIF](docs/images/gierer_meinhardt_rosettes.gif) |

| Lengyel-Epstein (CIMA) | BVAM (Fish Skin) | Barkley (Cardiac Spiral) |
| :---: | :---: | :---: |
| ![Lengyel-Epstein CIMA GIF](docs/images/lengyel_epstein_cima.gif) | ![BVAM Fish Skin GIF](docs/images/bvam_fish_skin.gif) | ![Barkley Cardiac Spiral GIF](docs/images/barkley_cardiac_spiral.gif) |

| Oregonator (BZ Spirals) | Klausmeier (Tiger Bush) | Mimura-Murray (Plankton) |
| :---: | :---: | :---: |
| ![Oregonator BZ Spirals GIF](docs/images/oregonator_bz_spirals.gif) | ![Klausmeier Tiger Bush GIF](docs/images/klausmeier_tiger_bush.gif) | ![Mimura-Murray Plankton GIF](docs/images/mimura_murray_plankton.gif) |

| Swift-Hohenberg (Fingerprints) | Cahn-Hilliard (Spinodal) | 3D Turing Volume (`Slice3D` & `VolShow`) |
| :---: | :---: | :---: |
| ![Swift-Hohenberg Fingerprints GIF](docs/images/swift_hohenberg_fingerprints.gif) | ![Cahn-Hilliard Spinodal GIF](docs/images/cahn_hilliard_spinodal.gif) | ![3D Turing Volume GIF](docs/images/turing_3d_volume.gif) |

---

## Implemented Biomathematical Models (14 Total)

| # | Model | Citation | Biological / Chemical System | Patterns |
| --- | --- | --- | --- | --- |
| 1 | **Gray-Scott** | Pearson (1993) | Autocatalytic reaction & cellular mitosis | Mitosis/bacteria, coral, labyrinths, worms, waves |
| 2 | **Brusselator** | Prigogine & Lefever (1968) | Trimolecular chemical oscillator | Hexagonal spots, stripes |
| 3 | **Schnakenberg** | Schnakenberg (1979) | Glycolysis & activator-depleted morphogenesis | Leopard spots, stripes |
| 4 | **Thomas** | Thomas (1975) / Murray | Substrate-inhibited enzyme & mammalian coats | Mammalian spots, zebra stripes |
| 5 | **FitzHugh-Nagumo** | FitzHugh (1961) / Nagumo (1962) | Excitable nerve & cardiac media | Labyrinths, spiral waves |
| 6 | **Gierer-Meinhardt** | Gierer & Meinhardt (1972) | Hydra regeneration, vertebrate limbs, feline coats | Leopard spots, jaguar rosettes, stripes |
| 7 | **Lengyel-Epstein** | Lengyel & Epstein (1991) | CIMA chemical reaction (1st lab Turing pattern) | Hexagonal honeycombs, stripes |
| 8 | **BVAM** | Barrio-Varea-Aragón-Maini (1999) | Angelfish, zebrafish & pufferfish skin | Stripes (`C=0`), spots (`C<0`), reticular webs (`C>0`) |
| 9 | **Barkley** | Barkley (1991) | Excitable cardiac tissue | Archimedean spirals, tight meandering spirals |
| 10 | **Oregonator** | Field-Körös-Noyes (1974) | Belousov-Zhabotinsky chemical oscillator | Counter-rotating chemical spirals, pacemaker target waves |
| 11 | **Klausmeier** | Klausmeier (1999) | Semi-arid dryland vegetation ecology | Uphill-migrating tiger bush (with runoff advection), fairy circles |
| 12 | **Mimura-Murray** | Mimura & Murray (1978) | Spatial prey-predator ecology | Plankton blooms & ecological patchiness |
| 13 | **Swift-Hohenberg** | Swift & Hohenberg (1977) | Dermal/fingerprint ridges & elastic buckling | Fingerprint labyrinths, hexagonal cellular lattices (4th-order) |
| 14 | **Cahn-Hilliard** | Cahn & Hilliard (1958) | Cell membrane lipid rafts, condensates, mussel beds | Conserved spinodal labyrinths & coarsening droplets (4th-order) |

---

## Building & Running

```bash
git submodule update --init --recursive
cmake --preset clang-release   # or gcc-release
cmake --build --preset clang-release -j
ctest --test-dir cmake-build-clang-release --output-on-failure

# Launch interactive 2D / 3D ImVis laboratory
./cmake-build-clang-release/bin/TuringViewer

# Capture all 8 README showcase screenshots offscreen (no GUI popup)
./cmake-build-clang-release/bin/TuringViewer --capture-docs docs/images

# Capture animated GIFs for all 14 models + 3D volume offscreen
./cmake-build-clang-release/bin/TuringViewer --capture-gifs docs/images
```
