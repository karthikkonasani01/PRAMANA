# Peer-review-style assessment (self-review before submission)

**Recommendation for a conference track on applied ML or agricultural informatics: accept with minor revisions, likely as a short paper.**

## Strengths
1. **Honest evaluation design.** Three protocols are kept separate and named. Few yield papers do this.
2. **Leakage finding is concrete and useful.** The base-paper reproduction shows exactly why a 99.99% R² happens and what remains under a temporal split.
3. **Negative results are reported with confidence intervals** (eight candidates, weather, agents). This is a contribution, not a weakness.
4. **Reproducibility.** Frozen tags, pre-registration, hashed data, and figures regenerated from saved CSVs.

## Weaknesses a reviewer will raise
1. **The verifier is modest.** AUROC 73–80 and FA 52–64% under the default policy. Expect "what is the practical value?" The Discussion answers this (entry errors, triage), but the abstract should keep the entry-error result prominent.
2. **Small independent test.** 11 unreliable cases; the FA CI spans 25–91%. A reviewer may ask for more crops or states. This cannot be fixed without new data.
3. **The "multi-agent" framing.** Agents add vetoes and explanations but no measurable ranking signal. A reviewer may see the title as overstating them. Consider "Agronomic Evidence Agents" or moving "multi-agent" out of the title if a reviewer objects.
4. **Unit of analysis is state-level.** Policy users often need district figures.
5. **Novelty.** Each component (ridge, conformal, Platt, selective classification) is standard. The novelty is the combination, the protocol and the application. Say this plainly if challenged.
6. **The coverage policy lowers FA by lowering coverage.** This is a trade-off, not an improvement in discrimination. The paper says so, and it must stay said.

## Minor issues
- Table IV mixes prediction and verification rows; acceptable for space.
- Fig. 2 arrows are dense at the agents box; readable at print size.
- Page 6 has about half a column free. Use it for an expanded limitations paragraph or a per-crop result if a reviewer asks.

## Before submission (team action required)
- Confirm author order, spellings, emails, corresponding author and the guide's designation and authorship eligibility (red placeholders in the PDF).
- Fill in contributions, funding, COI and repository link.
- Check the target venue's AI-use disclosure wording and page limit (some count references, some do not).
- Choose a venue and apply its template. Remove `\todo` red text.
