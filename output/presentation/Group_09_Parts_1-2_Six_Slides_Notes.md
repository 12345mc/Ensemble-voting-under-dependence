# Ensemble Voting under Dependence

Parts 1–2 · Speaker 1

## Slide 1 — Ensemble Voting under Dependence

Look at the three voters on the right. We test all three on the same examples. Each gets 70 percent right. Now pick one example. If just one voter is wrong, the other two outvote it. If two are wrong together, the majority is wrong too. Those three percentages tell us how often each voter errs, but how often do their errors coincide? That is the missing piece behind the question mark. We’ll first calculate majority accuracy under independence, then see how low it can go when we know only the individual accuracies.

## Slide 2 — What determines majority accuracy?

The indicator Z sub i is one when voter i gets this example right. Add those indicators and we get S, the number of correct votes. With an odd number of voters, majority succeeds when S reaches m. So A is the probability of that event across examples. If all voters have the same accuracy p and are mutually independent, S has a binomial distribution. For three voters, a win means exactly two or all three are correct. Those probabilities add to 78.4 percent. That answers our opening question under independence.

## Slide 3 — Adding two independent votes

Why does adding two independent voters help? Starting with two n plus one voters, the threshold rises from n plus one to n plus two. A loss flips only if the old count was n and both new voters are right. A win flips only if the count was n plus one and both newcomers are wrong. Subtract the two flip probabilities. Everything except two p minus one is positive for p strictly between zero and one. This gives the direction of change. For large K, the fraction of correct votes concentrates around p, so a majority wins with probability tending to one above one half, and to zero below it. At one half, symmetry keeps accuracy at one half. At zero or one it is constant as well.

## Slide 4 — A sharp guarantee from marginals alone

Now keep the individual accuracies at p and allow any dependence. The mean correct count is still K times p. Losing examples occur with probability one minus A and have at most m minus one correct votes. Multiply the probability by that cap to bound their contribution to the overall mean. Winning examples contribute at most K times A. Solving for A gives the lower bound on the left.

To see why it is sharp, make both caps exact. With three voters, use one correct vote on a loss and three on a win. Matching the mean of 2.10 forces a win probability of 55 percent. On each loss choose the one correct voter uniformly. Every voter is then right on 55 percent of examples plus one third of the other 45 percent, exactly 70 percent. This construction checks both the marginals and the claimed minimum. For a positive bound at any K, use all K correct votes on wins and choose m minus one correct voters uniformly on losses. When the bound is zero, choose the correct count from the floor and ceiling of K times p with that mean. Both counts fall below the majority threshold, and a uniform subset preserves every marginal.

## Slide 5 — What changes as the ensemble grows?

Each point uses the same individual accuracy, 70 percent. At one voter the curves meet. At three they separate into the two numbers we just derived: 78.4 percent under independence and a 55 percent sharp guarantee from marginals alone. The blue curve approaches one. On the lower curve the dependence can be chosen separately at each ensemble size. Rewriting the sharp bound gives two p minus one plus a positive term that shrinks as K grows. Here the limiting guarantee is 40 percent. That lower curve measures what the individual accuracies alone guarantee about majority voting.

## Slide 6 — Equal means can give different guarantees

Finally, what if the individual accuracies differ? Apply the same two caps to a subset of j voters. Every subset of that size has the same caps, but the top j voters have the largest expected correct count. Take the strongest bound over j. This gives the lower endpoint. Flipping every correctness indicator exchanges a majority win and a majority loss because K is odd. That gives the upper endpoint from the same formula.

Three equal voters at 75 percent guarantee 62.5 percent. Keep that mean and instead take 85, 85 and 55 percent. The two strongest voters are both correct on at least 70 percent of examples, enough for a majority. The sharp formula gives exactly 70 percent. What more could we guarantee if we also knew how often two voters are correct together? My teammate takes up that question in Part 3.
