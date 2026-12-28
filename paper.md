---
title: "GPUMD-Wizard: A Python package for atomistic modeling and material-property evaluation"
tags:
  - Python
  - atomistic simulation
  - machine-learned interatomic potentials
  - GPUMD
  - materials workflows
authors:
  - name: Jiahui Liu
    orcid: "0009-0001-3396-3482"
    affiliation: 1
    corresponding: true
affiliations:
  - index: 1
    name: Zhongguancun Institute of Artificial Intelligence, Beijing, China
date: 10 September 2026
bibliography: paper.bib
---

# Summary

Atomistic materials simulations require more than a molecular-dynamics engine or an interatomic potential. Researchers must also construct physically meaningful structures, introduce defects and deformations, evaluate whether a potential reproduces relevant material properties, prepare simulation directories, and retain the structures associated with each numerical result. These steps are commonly implemented as project-specific scripts, which makes them difficult to reuse and compare across materials.

GPUMD-Wizard is an open-source Python package that organizes these steps as scriptable materials workflows. It uses Atomic Simulation Environment (ASE) structures and calculators as its common interface [@Larsen2017jpcm] and connects them to Graphics Processing Units Molecular Dynamics (GPUMD) [@Fan2022jcp; @Xu2025mge] and neuroevolution potential (NEP) models [@Fan2021prb; @Fan2022jpcm]. The package supports alloy and defect structure preparation, property evaluation with ASE-compatible calculators, selected extended-XYZ dataset operations, molecular dynamics and Monte Carlo sampling, and GPUMD input preparation. It brings the physical choices linking these operations into reusable research scripts.

# Statement of need

NEP models are commonly assessed first through energy, force, and virial errors on training and test data [@Fan2021prb; @Fan2022jpcm]. Such aggregate errors do not establish whether a model is suitable for a specific materials problem; independent benchmarks have exposed systematic errors in surfaces, defects, migration barriers, phonons, and high-energy states [@deng2025npjcm]. A potential used for radiation damage, for example, must also be inspected at short interatomic distances and for defects, migration paths, and highly distorted configurations [@Liu2023prb]. Alloy studies introduce further choices about lattice prototypes, finite-cell compositions, chemical reference states, and chemical disorder. Each choice affects the physical meaning of the result, yet it is often hidden inside a sequence of one-off scripts.

GPUMD-Wizard targets researchers who develop or apply NEP and other ASE-compatible interatomic potentials, particularly for metals, multicomponent alloys, defects, and irradiation-related simulations. It links structure and dataset preparation to property calculations and GPUMD simulations. The package provides reusable operations for constructing and perturbing atomic configurations, evaluating physically interpretable properties, selecting candidate training frames, and preparing GPUMD runs. For methods that produce both structures and scalar summaries, it writes them side by side so that they can be inspected together.

Energies and forces are supplied by the selected calculator, while the reliability of a result also depends on reference states, supercell sizes, boundary conditions, workflow definitions, and convergence parameters. GPUMD-Wizard makes these decisions visible at the Python-workflow level, where they can be inspected, changed, and reused.

# State of the field

Several projects support the evaluation of interatomic potentials. OpenKIM archives interoperable models and applies standardized tests to compare their predictions [@Karls2020jcp]. The NIST iprPy framework provides reproducible property calculations and tools to run them at scale and store the results [@Hale2018msmse]. pyiron organizes simulations into managed jobs with persistent data [@Janssen2019cms], and atomate2 composes workflows across electronic-structure codes and machine-learned force fields, including workflows for elastic properties and defects [@Ganose2025dd]. TorchSim emphasizes batched execution of atomistic simulations and structural relaxations on GPUs using PyTorch [@Cohen2025aisci].

GPUMD-Wizard shares several of these property calculations and connects them to the preparation and reuse of specific alloy and defect configurations. For example, an alloy study may generate a particular arrangement of elements, compare its bulk and defect energies, retain the relaxed structures for inspection or further sampling, and prepare a GPUMD irradiation run from a selected configuration. A standardized benchmark can establish how a potential predicts a property, while this sequence also needs to carry specific configurations between steps. Implementing the sequence in a workflow manager would tie its use to that system's job and storage conventions. A standalone library lets researchers compose the sequence in an ordinary Python script using ASE structures and calculators. It reuses calorine for access to NEP models and Phonopy for lattice dynamics [@Lindgren2024joss; @Togo2023JPCM].

# Software design

Keeping structures as ASE `Atoms` lets researchers pass a generated alloy or defect to an existing ASE tool and exchange the calculator while keeping the geometry and property protocol fixed. Each calculator must supply the quantities that the protocol uses. For example, a fixed-geometry energy evaluation can use a calculator that provides energies alone, while a variable-cell relaxation also needs forces and stress. GPUMD-specific data such as atom groups use metadata conventions that callers must preserve when passing structures between tools.

Each property workflow owns the construction of its reference and the sequence of calculations, with individual energy and relaxation operations delegated to the calculator and ASE. For example, a surface energy compares a slab with a periodic bulk reference that shares its in-plane repeat and chemical occupations. The slab is created from that reference before its own fixed-cell relaxation, and both structures are written to the output. Matching the occupations matters for a disordered alloy because independently sampled occupations would mix the energy of creating the surfaces with changes in the chemical arrangement. The reference construction is therefore part of the property workflow, and the saved structures let users inspect the pair behind the reported value.

Property summaries and extended-XYZ configurations are written as files that can be inspected independently. GPUMD preparation also produces a separate run directory containing the structure, commands, and potential file. A researcher can inspect or copy those inputs before running GPUMD locally or on a cluster. This keeps individual calculations easy to run from a script, while recording settings such as the calculator version and coordinating batches or restarts are responsibilities of the surrounding workflow.

# Research impact statement

Version 1.0 of GPUMD-Wizard was archived in 2024 [@wizard]. The UNEP-v1 study used GPUMD-Wizard to calculate energetics, elastic properties, and phonon dispersion relations for a general-purpose potential covering 16 metals and their alloys, and cited the archived release [@Song2024nc; @wizard]. The GPUMD 4.0 ecosystem article subsequently described GPUMD-Wizard as a package for automated material-property and GPUMD workflows [@Xu2025mge]. More recently, the NEP89 study used GPUMD-Wizard in its static-property benchmarks and cited the archived software release [@liang2026ncs; @wizard].

The repository complements these publications with worked scripts and selected outputs for property evaluation, structure generation, dataset processing, and GPUMD preparation. Examples include elemental-metal and multicomponent-alloy calculations, connecting potential files and atomic structures to property summaries and simulation inputs. The published applications and accompanying examples document use across element-specific, multicomponent, and foundation-potential projects.

# AI usage disclosure

The author primarily wrote the GPUMD-Wizard software and made its core design decisions. OpenAI Codex, using GPT-5.5, GPT-5.6, and GPT-6, assisted mainly with code completion and was also used to generate test code. Codex was used to draft and revise the manuscript and to revise repository documentation. The author has reviewed, edited, and validated all AI-assisted code, tests, repository documentation, and manuscript text, and retains responsibility for the software and this paper.

# Acknowledgements

The author acknowledges the developers and maintainers of ASE, GPUMD, calorine, and phonopy, on which GPUMD-Wizard builds.

# References
