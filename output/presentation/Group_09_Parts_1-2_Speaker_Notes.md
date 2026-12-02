# Ensemble Voting under Dependence

Parts 1–2 · Speaker 1

## Slide 1 — Ensemble Voting under Dependence

Look at the three voters on the right. We test all three on the same examples. Each gets 70 percent right. Now pick one example. If just one voter is wrong, the other two outvote it. If two are wrong together, the majority is wrong too. Those three percentages tell us how often each voter errs, but how often do their errors coincide? That is the missing piece behind the question mark. We’ll first calculate majority accuracy under independence, then see how low it can go when we know only the individual accuracies.

## Slide 2 — What determines majority accuracy?

All classifiers vote on the same random example. Let Z sub i be one when classifier i is correct, and zero otherwise. Its average is its individual accuracy, p sub i. S counts correct votes on this one example. Averaged over examples, the probability that S reaches the majority threshold is A. For three voters, that threshold is two. We first calculate A under independence. Then we ask for the smallest A compatible with the same individual accuracies.

## Slide 3 — Adding two independent votes

With two n plus one independent voters of common accuracy p, the count is binomial. Its upper tail gives majority accuracy. Adding two voters raises the threshold from n plus one to n plus two. An old loss flips to a win only at S equal to n, when both newcomers are right. An old win flips to a loss only at S equal to n plus one, when both are wrong. Subtract those two probabilities. The binomial coefficients agree, leaving a positive factor times two p minus one for p strictly between zero and one. So the sign changes at one half. At p equal to 0.70, three voters give 0.784. For any fixed p above one half, independent majority accuracy tends to one as more voters join. What survives when independence is dropped?

## Slide 4 — A sharp guarantee from marginals alone

Keep the individual accuracies at p. We still know the mean count: K times p. To see where the first term comes from, count the correct votes on losing examples. Such examples make up a fraction one minus A, and each has at most m minus one correct votes. Their contribution to the overall mean is at most the product of those two numbers. Winning examples contribute at most K times A. Solving this inequality tells us how often majority must win.

Can the vote really win that rarely? Make both caps exact. With three voters, put exactly one correct vote on a loss and all three on a win. Matching the known mean of 2.10 gives one times one minus A, plus three times A, equal to 2.10. So A is 0.55. On a loss, choose the one correct voter uniformly. Now each voter is right on 55 percent of examples plus a third of the remaining 45 percent, exactly 70 percent. That checks the marginals and proves the lower bound is attained.

The same construction works for any positive bound: all K correct on a win, a uniformly chosen set of m minus one correct on a loss. For fixed p above one half and below one, the sharp guarantee tends to two p minus one as K grows. At p equal to 0.70, that limit is 40 percent.

## Slide 5 — Unequal accuracies change the bound

When the voters have different accuracies, we can use the same counting argument on just the strongest j voters. Why choose those j? Every subset of that size has the same two caps, but the strongest voters have the largest expected count. They force the largest lower bound for that size. Taking the maximum over sizes gives the sharp guarantee on the right.

For three voters each at 75 percent, the previous formula gives 62.5 percent. Now keep the same mean but use 85, 85 and 55 percent. Each of the top two errs on only 15 percent of examples. On at least 70 percent, neither errs, which already gives two correct votes. In the formula, the top two give 0.70, while all three give only 0.625. The sharp lower bound takes the larger value.

So far we have only used individual accuracies. What if we also know how often two classifiers are correct together? That is the question my teammate takes up in Part 3.
