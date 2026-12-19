# Monte Carlo variance-reduction animations

Two silent 13.5-second, 16:9 demos for the counterparty credit risk presentation. Both use the same one-year stock-forward example under risk-neutral Black–Scholes. They estimate discounted positive exposure at maturity, not a complete CVA.

- **Antithetic sampling:** The first illustrated shock is +1, paired with −1. Subsequent illustrated shocks and the repeated-run histograms use seeded draws. The histograms use the same axes and bin widths. Each estimate uses 64 payoff evaluations, either 64 independent draws or 32 mirrored pairs.
- **Control variates:** The animation follows a single batch of 64 scenarios. On the first number line the batch’s average discounted stock price is $104.00, compared with a known mean of $100.00. On the second line the raw average exposure ($12.00) moves to the adjusted estimate ($9.45) after subtracting about $2.55. Seed 353092 selects this easy-to-read batch. The fixed coefficient (~0.637) comes from the model, not the displayed sample. The standard errors use a separate set of runs.

With the included seed, the standard deviations of the estimates over 2,000 runs are $1.76 (plain), $1.31 (antithetic), and $0.72 (control). The one-year benchmark is $9.41. These are illustrative results under the chosen parameters.

## Reproduce or edit

Requires Node 22+, Chromium, and FFmpeg for video export.

```sh
node verify-model.mjs
node make-pages.mjs
npm run dev
npm run render -- --output antithetic-sampling.mp4
npm run render -- control --output control-variates.mp4
```

Edit `assets/model.js` for the model, `assets/animation.js` for the plots and timings, or `make-pages.mjs` for the headings. Run `node make-pages.mjs` after an edit to refresh the secondary composition and copy the shared assets. For the control-variate preview, run `npx hyperframes@0.10.2 preview control`.

## Two-part scatterplot sequence

Run `node make-control-plots.mjs` to build the one-point and all-points versions. Both use the same deterministic batch of 64 scenarios. The highlighted scenario is number 14. The first number line compares its $109.32 discounted stock price with the $100 known mean. The second shows its contribution move from $12.28 to $6.34 after subtracting about $5.94, without changing the stock value. The second chart applies that rule to all points simultaneously and labels the shared population mean of $9.41. The two averages in any one finite batch need not be equal.

```sh
npx hyperframes@0.10.2 preview point
npx hyperframes@0.10.2 preview scatter
npx hyperframes@0.10.2 render point --output control-variate-one-point.mp4
npx hyperframes@0.10.2 render scatter --output control-variate-all-points.mp4
```

## Coefficient sweep

Run `node make-control-overshoot.mjs` and then `npx hyperframes@0.10.2 render overshoot --output control-variate-overcorrection.mp4`. The curve is the model variance divided by raw variance. The histogram uses the same 2,000 seeded batches at every coefficient (64 payoffs each), and the vertical benchmark is the model’s expected exposure, approximately $9.41. Coefficients move from zero to the population optimum, to twice the optimum, and then to 1.60. The normalized analytical variance is unchanged at twice the optimum and rises to about 2.07 at 1.60.
