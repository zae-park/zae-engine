# Development

This documentation describes the source revision used to build it. A development artifact is not a release or proof of deployment. The version shown in the browser title is taken from package metadata.

- [Roadmap and phase gates](https://github.com/zae-park/zae-engine/blob/dev/TODO.md)
- [Current implementation and verification](https://github.com/zae-park/zae-engine/blob/dev/docs/handoff/CURRENT.md)
- [Contribution and review conventions](https://github.com/zae-park/zae-engine/blob/dev/AGENTS.md)
- [Releases and changes](https://github.com/zae-park/zae-engine/releases)

Public imports, compatibility, and the installed-wheel baseline are reviewed with each implementation. CUDA, full pretrained weights, online loggers, and export/runtime parity are separate verification targets.

Build the documentation using the [documentation contributor guide](https://github.com/zae-park/zae-engine/blob/dev/docs/README.md). Korean and English authored pages are paired by path; generated Python docstrings are retained in their original language.

## Documentation channels

- [Stable](https://zae-park.github.io/zae-engine/): the last authorized main publication.
- [Dev](https://zae-park.github.io/zae-engine/dev/): the latest verified dev source.
- [Version archives](https://zae-park.github.io/zae-engine/versions/): stable snapshots keyed by package metadata version and source commit.

Each artifact includes a build-info.json manifest with the exact source revision, channel and dirty-worktree marker. Version labels are not proof of a published PyPI release. Archives become available with an authorized stable publication.
