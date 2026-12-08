# Domicile tool sources

The filesystem implementation and sandbox helpers are adapted from
[openconstruct/Domicile](https://github.com/openconstruct/Domicile), inspected
at commit `74e3992` (2026-11-03).

Wordfactory narrows Domicile's tool tiers to `Read`, `Glob`, `Grep`, `Write`,
`Edit`, and sandboxed `Bash`. Web, image, wakeup, display, background-job, and
Google tools are not exposed here. Wordfactory adds per-assignment read/write
root injection and a standard-library MCP transport.

The upstream repository did not contain a `LICENSE` file at the inspected
commit. The Domicile author has authorized this reuse. Recommended Wordfactory
license: Apache-2.0, with its explicit patent grant.
