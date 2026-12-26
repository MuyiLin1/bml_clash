# How does a Clash bot learn when to attack?

Imagine you are playing Clash Royale. Your opponent has just sent a group of troops down the left lane. You have enough elixir to send a Hog Rider down the right lane. If you attack now, will you have enough left to defend?

That is the problem we want the bot to solve. Start with one decision. By the end of this guide you will be able to follow that decision through the simulator, see why the bot changes its mind after training, and read the team's results.

**New to machine learning?** Read sections 1–5 first. No Python or calculus is required. The code links are optional. Each opens the lines that implement the idea in the version we studied.

[Interactive HTML version](clash.html) · Download the file and open it in a browser to try the probability sliders.

## 1. What information does the bot get?

In Clash Royale each player tries to destroy the other player's towers while protecting their own. Playing a card costs a resource called **elixir**, which refills over time. Spending it now limits what you can do next. We use an eight-card deck called Hog 2.6. Four cards are available in your hand at once. Playing one brings another into your hand.

For our example, suppose we have five elixir. Hog Rider costs four. Cannon costs three. If we attack, we have one left. If we defend with Cannon, we have two left. We can also wait. Waiting preserves options, but the enemy keeps moving.

The **simulator** is a program that runs a battle. It tracks where troops are, how much health they have, which cards come next and what happens when both players act. It can run many battles without a person touching a phone.

The **state** is everything the simulator needs to continue the game. The **observation** is the part the bot gets to see. We can see an enemy troop on the left. We may have to estimate how much elixir the opponent has left. Two games can look identical to us while the opponent holds different cards.

**Find it in the code.** [The deck and the input builder](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/model.py#L15-L39) show the card names and four inputs. Think of spatial as a stack of board maps, vector as a list of other facts, and the two masks as maps and a list marking which actions are legal.

## 2. What is an MDP?

Imagine recording one row every half second. Each row says what the position was, what we did, what happened next and what feedback we got. A sequence of these rows is a **trajectory**. A whole game is one **episode**.

A **Markov decision process**, or **MDP**, is a mathematical description of this kind of repeated choice. Here are the five pieces for our example.

- **State.** What is true right now? The enemy troops are approaching and we have five elixir.
- **Action.** What can we choose? Wait, or play a card on a legal tile.
- **Transition.** How does the world change? We pay for Hog Rider, both sides' troops move and the opponent may respond.
- **Reward.** What numerical feedback do we receive? Our training game can give intermediate feedback as well as an outcome at the end.
- **Discount.** How much do later rewards count? With a discount of 0.999 per step, one unit received one step later counts as 0.999 now.

**What does Markov mean?** If the state is complete, knowing how we reached it adds no information needed to predict the next state once the actions are specified. A screenshot alone could miss a troop's attack timer. A complete simulator state would include it.

Clash adds two complications. Both players choose actions, and each sees only part of the state. With a fixed opponent we can think of their responses as part of the transition rule. From the player's perspective this is a partially observed problem. During self-play the opponent can also change as training progresses.

**Find it in the code.** In [Pool.collect](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/rollout.py#L48-L88), follow one pass through the loop. Look for the two players' observations, the sampled actions, env.step and the two rewards. The line that resets a finished game marks an episode boundary. William's [MDP notes](https://williamc.me/teaching/bandits-rl/#mdp-policy) develop the notation.

## 3. How do network outputs become decisions?

A **neural network** is a calculation with adjustable numbers called weights. We give it the observation and it returns scores. Training changes those weights so that the same position can produce different scores tomorrow.

Muyi's V3 uses the same first part of the network for two jobs. This shared part, called the **encoder**, turns the board into 128 learned numbers at each tile. Each number is a feature. For example, a useful feature might respond to nearby enemy troops. We have not identified a particular channel that means danger.

- The **actor** scores possible moves. Its final calculation is called the policy head.
- The **critic** predicts how much discounted reward we expect from here if play continues. Its final calculation is called the value head. A value of 0.4 need not mean a 40% chance of winning.

Why so many scores? The board is 32 by 18, or 576 tiles. Four hand slots times 576 tiles gives 2,304 possible placements. Add one for waiting. That makes **2,305 scores**. A mask rules out illegal moves, such as playing a card we cannot afford.

Imagine only three choices remain. The raw scores, also called **logits**, are 0 for waiting, 1 for Hog right and 0 for Cannon. We turn them into probabilities with **softmax**.

1. Raise the number e, approximately 2.718, to each score. We get 1, 2.718 and 1.
2. Add them. The total is 4.718.
3. Divide each by that total. We get about 21.2%, 57.6% and 21.2%.

This list of probabilities for the current observation is the **policy** at that observation. We write π(a | o) for the probability of action a given observation o. A random draw from this list produces one action. If we revisit the same situation 100 times, we expect about 58 attacks on average. We do not require exactly 58.

**Try it.** If we lose enough elixir that Hog becomes illegal, what happens to the other two probabilities? They become 50% each because the two remaining scores are equal. Giving an illegal action a score of zero would still give it a positive chance. That is why the mask matters.

**Find it in the code.** [distribution](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/model.py#L44-L45) masks scores and returns log probabilities, a convenient numerical representation. [The sampling loop](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/rollout.py#L55-L73) converts them back to probabilities and draws a move. [unpack](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/features.py#L9-L19) converts a move number back to a hand slot and a tile. See also [William's network example](https://williamc.me/teaching/bandits-rl/#gae-from-table-network).

## 4. Where does the bot get its first strategy?

One way to start is to watch recorded matches. Pause just before a player acts, give the network the observation, and ask it to predict what they did. If they chose Cannon and the bot assigned Cannon only 2%, we make a larger correction than if it assigned 90%. Learning from recorded choices is **imitation learning**. We call the resulting player a **clone**.

A replay tells us what happened after Cannon. It cannot tell us what would have happened after Hog. And once the clone makes a different move, it may encounter positions missing from the recordings. This is why [research on imitation learning](https://proceedings.mlr.press/v15/ross11a.html) pays attention to which states the learner visits.

In **self-play**, two copies of a policy play each other in the simulator. We get new positions, decisions and rewards. The bot can discover a good attack even if no demonstration showed it. Generating more games solves one data problem. It does not fix inaccurate game rules or a shortage of diverse opponents.

Our starting point is **Muyi's V3**, the saved S-batch8k-s0 player at 075M. A saved set of learned weights is a **checkpoint**. We load the matching critic so its predictions describe the same trained player. We keep an unchanged copy to measure progress.

**Find it in the code.** Start with the team's [original cloning script](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/v2_clone.py#L25) and [self-play configuration](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/v2_selfplay.py#L106-L173). Then read [the V3 loader](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/model.py#L52-L80). It checks that the actor files match before loading the critic. [The replay filter](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/model.py#L95) requires all eight Hog cards to be visible. A matching deck alone cannot establish who played that seat.

## 5. How can the bot learn before the game ends?

Suppose we played Hog, dealt damage, then lost two minutes later. Was the attack a mistake? Maybe our defense was the mistake. Giving every move the same blame makes it hard to tell. This is the **credit assignment** problem.

The critic gives us a reference point. Imagine it expected 0.40 units of future reward before the attack. We receive 0.10 immediately. The critic now predicts 0.50 more. The numbers here are invented for the example.

**One-step surprise = 0.10 + 0.999 × 0.50 − 0.40 = 0.1995.** The result looks better than expected. If the game ended on that step, there would be no future reward. The surprise would be 0.10 − 0.40 = −0.30.

A bad defense might only become visible on the next step. Suppose the next surprise is −0.30. Including that second piece of evidence gives 0.1995 + 0.999 × 0.95 × (−0.30) ≈ −0.085. The sign has flipped. This is why looking ahead can change which move we reward.

**Advantage** estimates how much better or worse a chosen move was than expected. **Generalized advantage estimation**, or **GAE**, combines surprises like these, giving less weight to more distant ones. The extra 0.95 controls how rapidly that weight falls. The estimate can still be wrong.

William's short-horizon idea lets us update after a small window. At half a second per decision, 32 decisions cover 16 seconds. If the game continues, we use the critic to estimate what comes after the window. This is **bootstrapping**. We keep playing that same battle after the update. Short windows can give earlier feedback, but require more updates and rely more heavily on the critic.

**Find it in the code.** Read [advantages](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/rollout.py#L13-L22) from the last step backward. The done flag cuts off future credit at game end. Compare [the two boundary tests](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/test_continuation.py#L20-L43) with [William's GAE lesson](https://williamc.me/teaching/bandits-rl/#gae) and the [GAE paper](https://arxiv.org/abs/1506.02438).

## 6. How does PPO change the network?

A **loss** is a number we ask training to reduce. A **gradient** tells us how a small change to each weight would affect that loss. An **optimizer** uses those directions to change the weights a little at a time. One change can affect many different positions because the same weights are used across games.

Suppose attacking turned out better than expected. We want it to become more likely. But one lucky attack is weak evidence for changing our entire strategy. **Proximal policy optimization**, or **PPO**, limits how much extra credit one example can give a large change.

Imagine a particular attack had probability 10% when we collected the game. After some training it has probability 13%. The new probability divided by the old one is 1.3. With a positive advantage and our clip setting of 0.2, this sample gets no extra benefit above a ratio of 1.2. When the advantage is negative, the corresponding limit applies to decreases below 0.8. Other samples can still move the probability beyond these values.

Meanwhile the critic learns too. We give it a target formed from its old prediction plus the estimated advantage. We square its prediction error, so a miss in either direction costs something. The full trainer combines the policy loss with half this squared error.

**Find it in the code.** In [update](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/train.py#L51-L88), find returns, ratio, clamp, backward and optimizer.step in order. The first two build learning signals, clamp implements clipping, backward calculates gradients, and step changes weights. See [William's PPO walkthrough](https://williamc.me/teaching/bandits-rl/#ppo) and the [PPO paper](https://arxiv.org/abs/1707.06347).

## 7. When should we trust the replay player?

We tried two different ways of using replay data. Keeping them separate explains what went wrong in the first pilot.

### Experiment A · Choose between two moves

Suppose V3 wants to attack and the clone wants to wait. This is a disagreement about **timing**. If both want to play but one wants Cannon, it is a disagreement about the **card**. If they both want Cannon in different places, it is about the **tile**.

A **selector** is a third, small network that picks which player's proposal to follow. The simplest version has two adjustable numbers. One is the probability of following the clone on timing disagreements. The other applies when the players disagree about the play. If both proposed the same move, the selector has no influence.

**Feature engineering** means supplying information that might help explain when to trust each player. Imagine the clone recommends attacking. That recommendation might be better when the opponent is low on elixir and worse when our left tower is nearly destroyed. We give the selector estimates of those facts. Estimates of hidden resources can be wrong.

**Increasing dimension** here means adding more adjustable controls to the strategy. Two controls let us distinguish timing from other disagreements. Four let us respond to elixir and tower health. Eight add disagreement type and enemy presence. Sixteen include pressure, time, cost, placement and other details. We can start new controls at zero so yesterday's choices still work. Every extra control also gives us another way to fit lucky games.

**Find it in the code.** [Encoder.encode](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/features.py#L71) builds the inputs. [gate](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/arena.py#L78-L86) converts them into a probability. The [control table](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/ALGORITHMS.md#L28-L39) names each of the sixteen controls. These are separate from V3's 128 features per tile.

### How do we know which move mattered?

Save the position just before the disagreement. Play one copy with Hog and another with Cannon. Then use the same follow-up policy and matched random draws. The opponent can react differently because the board changed. Repeat with different draws.

Suppose Cannon wins seven of ten continuations and Hog wins four. The estimated gap is 0.30 in favor of Cannon. A large gap makes this a useful example to investigate. If both choices lead to the same outcome every time, this test gives the selector little reason to prefer either one. Ten trials still leave considerable uncertainty.

**Find it in the code.** [Arena.branch](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/arena.py#L206-L226) restores a position and tries alternatives. [The training pseudocode](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/ALGORITHMS.md#L41-L67) shows how the gap weights the example and why games are split before examples are extracted.

### Experiment B · Teach V3 directly

Instead of asking two players for advice at every move, change V3's own policy head. Keep the board encoder and critic fixed. Compute one direction from self-play and another from how well the head predicts recorded choices. Group waits and plays separately so thousands of waits cannot drown out the rarer card placements.

We can try a step along the self-play direction alone, or add a quarter as much of the replay direction after normalizing both directions to the same length. Other games in the window act as a quick check. We also measure **KL divergence**, a probability-weighted measure of how much one distribution differs from another. Identical distributions give zero. If the proposed policy puts very little probability on a move the old policy often chose, the old-to-new KL can be large.

We can reject every proposed step. Passing this quick check only means the update looked promising on those training examples. We still need complete games against an independent opponent.

**Find it in the code.** [step](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/optimize.py#L33-L61) splits whole games and computes the two directions. [trial](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/optimize.py#L63-L84) checks each proposal. Compare [the head-only experiment](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/README.md) with [full PPO](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/train.py#L141-L178), where the encoder and critic also change.

## 8. Can a flow help us find better updates?

Picture a sheet of graph paper. The horizontal axis says how much to follow self-play. The vertical axis says how much to follow replay examples. Each point is a proposed update. The point (1, 0) uses only self-play. The point (1, 0.25) adds some replay guidance. We can draw many points, but checking each one costs time.

**Random search** draws proposals without learning where previous successes occurred. **Flow search** tries to use the scores already collected to suggest where to look next.

1. Draw a random starting point. Pick a destination from previous proposals, favoring higher scores.
2. Pick a time between zero and one along the line joining the points. Teach a small network which direction and speed would carry the start to the destination.
3. Repeat with many pairs. The network learns an arrow for each location and time.
4. Start a new point and follow the learned arrows in small steps. Score the resulting proposal using the same checks as random search.

Mathematically we write dz/dt = v(z, t). The point z contains our proposed coefficients. The function v supplies the arrow. This rule for instantaneous motion is an **ordinary differential equation**, or ODE. Following it from start to finish gives a **flow map**, which takes a starting point to an endpoint. Moving a cloud of starting points this way changes where proposals are concentrated.

**Which trajectory?** A game trajectory records moves through a battle. A flow trajectory here records one proposal moving through coefficient space. The flow's time can go from zero to one while the simulator stays paused. We are not learning a flow over all possible sequences of card placements.

There are also two different searches in this repo. The selector search can grow from two to sixteen strategy controls. The V3 head search stays in the two directions above. In the eight-proposal head experiment, flow and random share their first four trials. Flow spends extra time fitting the arrow network before proposing the last four. That time must count.

**Find it in the code.** [Velocity.fit and transport](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/optimization/flow.py#L28-L60) learn and follow arrows. [The V3 proposal loop](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/optimize.py#L85-L114) shows when they are used. [The strategy search](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/optimization/search.py#L21-L63) includes extra ways to refine or filter guesses. [William's flow-map notes](https://williamc.me/teaching/neural-networks/#node-flow-map) and [Flow Matching](https://arxiv.org/abs/2210.02747) explain the mathematics.

## 9. What should we practice with limited compute?

**Practice the ending first.** Imagine a close game with 30 seconds remaining. It is cheaper to finish it repeatedly than to replay the opening each time. The selector research code starts from saved late positions, learns to estimate their outcomes, then works backward in 30-second segments. An earlier segment can use the later estimate. This differs from the 32-step PPO window, which starts at the beginning of a battle and keeps going. Starting from saved endings may miss situations a changed opening would create.

**Choose useful opponents.** A deck we always beat might teach us little. One we always lose to might be too hard for now. The practice sampler measures how our score changes after practice, shares some information between similar decks, and reserves 15% of the sampling mixture for uniform selection. That gives even neglected decks a chance. Measuring improvement on practice games is different from testing on fresh games.

**Find it in the code.** Compare [backward](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/curriculum.py#L33-L71) with [practice](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/curriculum.py#L72) and [the deck sampler](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/curriculum.py#L11-L32). These belong to the selector experiments. The GPU launcher uses Hog mirror games for training.

### Could we use a smaller network?

V3's actor has about 2.1 million adjustable numbers. Freezing the encoder saves work when calculating gradients. We still run the encoder every time the bot plays. A smaller network might reduce that recurring cost. The simulator might also be the slowest part, so we measure both.

**PCA asks how much information repeats.** Suppose two features almost always rise together. The points on a graph of those two numbers lie close to a diagonal line. We could store just the distance along that line and approximately recover both numbers. Principal component analysis, or PCA, finds directions like this, ordered by how much the data varies along them.

We fit these directions using some games. On separate games we keep fewer directions, reconstruct the 128 features and ask the original head to choose again. We count changed moves when at least two actions are available. A rarely needed defense could disappear even if most variation is preserved. This test runs the entire original network and measures sensitivity. It does not itself speed up play.

**Distillation actually trains a smaller bot.** V3 plays the games. A student with 64 channels and three blocks tries to reproduce all the teacher's legal move probabilities and its value estimate. In our three-action example the student sees the 21%, 58%, 21% split even if the sampled move was Cannon. Then we start fresh games and use PPO on the student's own moves. Measuring the student twice tells us what it lost during compression and what it learned afterward.

**Could we grow the student later?** A proposed extra block could return its input plus a learned correction. If the correction starts at zero, the added block initially preserves the policy. Later it can learn new behavior. This idea is still a proposal for the player. The existing flow network already uses a related trick when adding strategy coordinates.

**Find it in the code.** Trace [the PCA probe](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/pca.py#L14-L61), [the student constructor](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/train.py#L20-L30), [the two loss functions](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/train.py#L51-L83) and [the growing flow](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/optimization/flow.py#L7-L27). Further reading includes [William's PCA example](https://williamc.me/teaching/neural-networks/#autoenc-linear-autoencoders-do-pca), [Principal Component Networks](https://arxiv.org/abs/2006.13347), [Policy Distillation](https://arxiv.org/abs/1511.06295) and [Net2Net](https://arxiv.org/abs/1511.05641).

## 10. What if the simulator is wrong?

Suppose the bot learns a placement that makes two troops collide and miss the tower by a fraction of a tile. If the real game handles that collision differently, our apparently brilliant defense could fail every time.

William's original plan starts with video. Locate units, follow them between frames, map their positions to tiles and estimate how quickly they move. Use observed card plays to estimate hidden elixir and which cards could have returned to the opponent's hand. Compare predicted and recorded battles. If two plausible collision rules give opposite answers, that position is especially useful to check against real footage.

One proposed safeguard is to stay closer to demonstrated play where the simulator is less trustworthy and allow more exploration where it has been checked. The current head experiment instead measures drift from the previous player. Those are different reference policies.

**Would a differentiable simulator help?** A differentiable prediction lets us estimate how changing an input slightly changes an output. A learned world model could predict the board a few seconds after we play Cannon. We could try to send a learning signal back through those predictions. But choosing Cannon versus Hog is a discrete switch, and a prediction can be confidently wrong. Ordinary PPO learns from sampled actions and rewards without differentiating through the game. A learned world model remains a research proposal.

**Find it in the repo.** Read [the video and simulator plan](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/docs/overleaf_theory_notes.txt#L470-L660), [the proposed trust penalty and adversary](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/docs/overleaf_theory_notes.txt#L936-L966) and [the actual simulator call](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/rollout.py#L70-L89). [Dreamer](https://arxiv.org/abs/1912.01603) gives an example of learning through imagined trajectories.

## 11. What did our experiments show?

A **baseline** is the player we compare changes against. Our baseline is V3. The **ruler** is a fixed opponent used to score each candidate. We play both seats to reduce starting-side effects. A **seed** is a number used to reproduce random draws. We match decks, seats and seeds across players, so we can inspect exactly which results changed.

**Original benchmark.** V3 scored 86.08% across 1,200 simulator games against the ruler. This is specific to that test. It does not tell us the probability of beating a human.

**Choosing between two bots.** In [the 48-game selector pilot](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/research/v3-pilot/README.md), V3 scored 41, a fair mix 39 and the trained selector 22. The selector lost 21 games V3 won and won two that V3 lost. Only two of eight sampled training decisions distinguished the alternatives. That is one possible explanation for the weakness. The smaller student was not part of this experiment.

**Changing just the head.** On [a different 24-game panel](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/pilot/README.md), V3 and flow each scored 23. Random search scored 21 and fixed replay guidance 19. Flow changed the weights but matched all 24 V3 outcomes. The pure self-play control accepted zero updates. This control tried one direction with a fixed critic. It cannot tell us how full PPO performs.

**Did flow save time?** On one cached window the median over six trials was 1.094 seconds for flow and 1.075 for random. Neither accepted a step on that window. [Inspect the timing records](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/pilot/timing.json). So far we have no evidence of a speedup. Never compare 23/24 directly to 86.08% as evidence of improvement. They came from different games.

## 12. How do we run the next fair test?

1. **Keep V3 unchanged.** Load the original player and its matching critic. Save new players in separate directories.
2. **Train the direct version.** Both seats use the current policy. Collect short windows, estimate advantages, then update the shared encoder, actor and critic.
3. **Train the smaller version.** Save the student immediately after learning from V3. Let it play its own games and save it again after PPO.
4. **Compare four players.** Play V3, direct PPO, the student before PPO and the student after PPO against the same ruler. Award one for a win, half for a draw and zero for a loss.
5. **Check the cost and repeat.** Count the time used to teach the student. Repeat with independent training seeds, reserve fresh games for confirmation and test unfamiliar opponents before replacing V3.

The GPU script runs these two training paths. The selector, flow, PCA and endgame experiments are separate. The new comparison has passed CPU checks with disposable weights. We still need the trained V3 results to know whether either path improves play.

**Find it in the code.** Start with [the GPU instructions](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/GPU.md), then read [the launcher](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/gpu.sh) from top to bottom. [The training loop](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/train.py#L162) switches between teacher games and student games. [The evaluator](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/evaluate.py#L35-L83) runs both seats. [The comparison function](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/compare.py#L8) rejects incomplete matches before reporting gains and losses.

**First exercise for a team member.** Open [the game-by-game results](https://github.com/MuyiLin1/bml_clash/blob/1d789773630a2192211418db54408d057f880ad2/training/hog26/strategy_search/continuation/pilot/games.csv). Pick a row where the fixed replay method (guided) and V3 disagree. Identify the deck and seat, then explain what one game can tell us. Would you replace the baseline on that evidence alone?
