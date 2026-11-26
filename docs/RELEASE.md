# GitHub and manuscript release

## What to upload

`cyclic-peptide-diffusion_code.zip` contains source, documentation, split membership, integrity metadata and CI. It excludes model binaries, assay values, raw experiments and generated checks. Extract it, then upload the **contents of its repository directory** to a new GitHub repository. This task prepares local artifacts; it does not create or publish a remote repository.

The separate `reproduction_assets.zip` mirrors the relative paths expected by the code. For a public release, place permitted assets in a versioned GitHub Release or an archival repository and record stable URLs and SHA256 checksums. Resolve upstream data redistribution terms first; where mirroring is not permitted, supply an access route to upstream data and retain the frozen membership/checksums. The current core package reproduces training from frozen prepared tables rather than rebuilding the entire manuscript data-mining pipeline from a raw database download.

## Author-supplied metadata

Before calling the release final:

1. Add the actual author list and code reuse LICENSE chosen by the rights holder.
2. Add the real repository URL, software release tag/commit, and archived DOI once assigned.
3. Complete `CITATION.cff.example` and rename it to `CITATION.cff`; do not publish placeholder authors or an invented DOI.
4. Run the supplied GitHub Actions workflow after upload and inspect the result. Its presence here is not evidence of an online CI pass.
5. Verify the public data/weight links from a clean checkout using the documented commands, then attach the validation report to the release.

An example repository initialization, after extracting the code package:

```bash
git init
git add README.md README_zh-CN.md requirements.txt environment.yml .gitignore .github \
  paired_global paired_local absolute scripts tests configs splits metadata examples docs RIGHTS.md CITATION.cff.example
git commit -m "Release core cyclic peptide conditional diffusion implementation"
# Add the real remote URL supplied by the authors, then push the selected branch.
```

Avoid `git add -f` on ignored data/model directories. The supplied `.gitignore` keeps reproduction outputs and resource binaries out of routine commits.

## Manuscript Code and Data Availability

The following wording describes the **scope** of this release. Insert actual repository and archive identifiers only after publication; do not copy a claim of public availability before those links work.

**English scope statement:** The accompanying software implements graph-conditioned scalar diffusion for absolute PAMPA permeability and antisymmetric paired permeability differences. It includes the training and evaluation code, frozen split membership, experiment configurations, environment requirements and numerical verification procedures. Four frozen paired checkpoints and their integrity metadata support the reported strict-test inference. Public absolute-model experiments are supported by the full training recipes; absolute-model checkpoint binaries are not included in the initial resource bundle. Assay data derive from CycPeptMPDB and the MultiCycPermea-distributed benchmark and are subject to the upstream access and reuse terms. MD/QM and the complete comparator analyses are outside this core software release.

**中文范围说明：** 配套软件包含绝对 PAMPA 与反对称配对差值的图条件标量扩散实现，提供训练评估代码、冻结划分成员、实验配置、环境要求与数值核验流程。四个冻结配对检查点及其完整性记录用于严格测试推理复现；公共绝对任务提供完整训练命令，初始资源包未包含其最终权重。实验数据源自 CycPeptMPDB 与 MultiCycPermea 分发基准，访问和复用遵循上游条款。MD/QM 及完整对照分析不属于此核心代码发布范围。

## Versioning

The prepared release is version 0.1.0 dated 2026-11-26. Archive an immutable tag after metadata/data-link verification. Preserve all model/data hashes when updating documentation. A changed scientific implementation or split must receive a new version and a new validation report.
