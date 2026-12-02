# Sending packets over a noisy channel with a Hamming(7,4) code

Each 256-bit packet is split into 64 blocks of 4 bits. Each block is encoded into a 7-bit Hamming(7,4) codeword (448 bits sent), passed through a binary symmetric channel BSC(p), and decoded with a syndrome decoder.

## How to run

**In the browser (no installation):** open the notebook in Google Colab and choose *Runtime → Run all*. It downloads this repository and runs every task, question and the bonus.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuvala5799-dot/hamming-bsc/blob/main/hamming_bsc.ipynb)

**On your own computer:**

```sh
pip install -r requirements.txt
python test_hamming74.py   # Task 1: verify the encoder and decoder (prints a table)
pytest                     # same checks, run as tests
python simulate.py         # Task 2: simulate N = 10,000 packets for 15 values of p -> results.csv
python plot.py             # Task 3: draw the figure from results.csv -> figure.png
python ratio_plot.py       # extra: ratio Hamming/uncoded vs. p -> figure_ratio.png
python test_hamming15_11.py  # Bonus: verify the Hamming(15,11) encoder and decoder
python plot.py --bonus       # Bonus: the Task 3 figure with Hamming(15,11) added -> figure_bonus.png
```

`simulate.py` already simulates Hamming(15,11) as well, so `results.csv` contains the bonus columns.

## Files

| File | Contents |
| :---- | :---- |
| `hamming74.py` | G, H, R matrices; block and packet encoder and syndrome decoder |
| `test_hamming74.py` | Task 1 verification: 16 data words x (no error \+ 7 single-bit errors) |
| `simulate.py` | Task 2: BSC channel, uncoded and coded packet simulation, theory formulas |
| `plot.py` | Task 3: figure of recovered packets vs. p (simulation markers, theory lines) |
| `ratio_plot.py` | Extra figure: ratio of recovered packets (Hamming / uncoded) vs. p, with the 1.75x cost line |
| `hamming15_11.py` | Bonus: G, H, R matrices and syndrome decoder for Hamming(15,11) |
| `test_hamming15_11.py` | Bonus verification: 2048 data words x (no error \+ 15 single-bit errors) |
| `hamming_bsc.ipynb` | Colab notebook that walks through the whole assignment: Tasks 1-3, Questions 1-3 and the bonus |

## Task 1: encoder and decoder

- Encoding: x \= G·d (mod 2), bit order p1 p2 d1 p3 d2 d3 d4.  
- Decoding: syndrome z \= H·r (mod 2). Column j of H is j in binary, so for a single error at bit j, z \= H·e\_j reads as j. The decoder flips that bit, then extracts the data with R.  
- Verification: all 16 data words decode correctly with no error and with each of the 7 single-bit errors (128 cases).

## Task 2: simulation

- 15 values of p, log-spaced from 10⁻⁴ to 10⁻¹ (`np.logspace(-4, -1, 15)`); N \= 10,000 random packets per p.  
- BSC: every transmitted bit is flipped independently with probability p (a uniform random number below p means flip).  
- Uncoded: the 256 raw bits are sent. Coded: 64 Hamming(7,4) codewords (448 bits) are sent and decoded.  
- A packet is recovered only if all 256 decoded data bits are correct.  
- A fixed random seed (`--seed`, default 1\) makes the results reproducible.

## Task 3: results

![Recovered packets vs. p](figure.png)

Markers are the simulation (N \= 10,000 packets per p); lines are the theory formulas. The x-axis is logarithmic.

## Answers to the questions

### Question 1: shape of the curves, and when the 75% extra bits are worth it

**Shape of the curves.** Without coding, a single flipped bit anywhere in the 256 bits destroys the packet. The expected number of errors per packet grows directly with p (about 256·p), so the uncoded curve starts falling early: it is already down to about 44% at p ≈ 3×10⁻³ and close to 0% by 10⁻².

With Hamming(7,4), a single error in a block is corrected, so a packet is lost only if some 7-bit block receives two errors. Two errors in the same small block need two rare events at once, and their probability grows like p² rather than p. The coded curve therefore stays near 100% much longer (about 98.7% at p ≈ 3×10⁻³, where uncoded is at 44%), and then drops more steeply once double errors become common. On the log axis, Hamming tolerates a channel roughly 10 times noisier for the same success rate.

**Is the 75% extra worth it?** It depends on the point of view:

- **Reliability only:** Hamming recovers more packets than uncoded at every p, so in this sense it is always better.

- **Cost:** Hamming sends 448 bits instead of 256, 1.75 times as many. It is worth it when it recovers at least 1.75 times as many packets, which happens above the break-even point p\* ≈ 2.2×10⁻³. Below p\*, uncoded is good enough, and resending the few lost packets is cheaper than adding 75% to every packet. Above p\*, Hamming is the better choice compared to uncoded across the whole range: more packets, fewer resends, and a lower cost per correct bit.

- **Usability:** beating uncoded is not the same as being good enough. At high p, Hamming still loses most of its packets. Every lost packet must be resent and waits extra rounds, and only 4/7 of the transmitted bits are data, so the share of channel bits that become correct data is (4/7)·P(recovered):

| Hamming success | Average transmissions per packet | Share of channel bits that become correct data |
| :---- | :---- | :---- |
| 90% | about 1.1 | about 51% |
| 50% | 2 | about 29% |
| 10% | 10 | about 6% |

  The minimum acceptable success rate is therefore not something we calculate. It is a requirement set by the application, depending on what the user can pay for correct bits in bandwidth, delay and energy. A video call cannot wait many rounds, a background file download can, and a deep-space link cannot resend at all.

![Ratio of recovered packets, Hamming / uncoded](figure_ratio.png)

**Conclusion:** above p\* ≈ 2.2×10⁻³, Hamming is always the better choice compared to uncoded. Whether it is good enough depends on the minimum success rate the application requires. For example, with a 50% requirement (below it, each packet needs more than 2 transmissions on average), Hamming(7,4) is usable for 2.2×10⁻³ \< p \< 2.4×10⁻²; a stricter 90% requirement ends that range at about 9×10⁻³. Below the range coding is not needed; above it, both schemes fail. Hamming is still better than uncoded there, but not good enough, and a stronger code is needed.

### Question 2: two errors in one block

The decoder assumes at most one error per block: it reads the syndrome as the position of the error and flips that bit. With two errors at positions i and j, the syndrome equals the XOR of the two position numbers, i ⊕ j. That is always a third position, never 0 and never i or j, so the decoder flips a bit that was correct. The block ends up with three wrong bits and decodes to a different, valid codeword. The data is wrong, and nothing signals the failure.

**Concrete example** (output of the Question 2 cell in `hamming_bsc.ipynb`): data `1011`, with bits 1 and 2 flipped by the channel.

| Step | Bits (positions 1..7: p1 p2 d1 p3 d2 d3 d4) |
| :---- | :---- |
| Data d | `1 0 1 1` |
| Sent codeword x = G·d | `0 1 1 0 0 1 1` |
| Received r (bits 1 and 2 flipped) | `1 0 1 0 0 1 1` |
| Syndrome z = H·r | `1 1 0` → position 3 (1 ⊕ 2 = 3) |
| Decoder flips bit 3 | `1 0 0 0 0 1 1` (now bits 1, 2 and 3 are wrong) |
| Decoded data | `0 0 1 1` instead of `1 0 1 1` |

The syndrome points to bit 3, which was correct. After the flip, the block is the valid codeword of `0011`, so the decoder outputs wrong data and no check fails.

**Conclusion:** Hamming(7,4) corrects any single error in a block, but two errors always produce wrong data, and the decoder cannot detect them. This is why the coded curve falls once two errors per block become likely. The problem can be reduced by adding an eighth bit to each block, an overall parity bit (extended Hamming(8,4)). It lets the decoder detect two errors, although not correct them, so the receiver can ask for the packet to be resent.

### Question 3: longer packets (k \= 1024\)

**1\. A longer packet breaks more easily.**  
&nbsp;A packet counts as received only if *every* bit in it is correct. A 1024-bit packet is like four 256-bit packets in a row, and all four have to succeed. So even when each short packet has a good chance, the long one is much weaker. For example, 90% for each short packet becomes only about 66% for the long one (0.9 × 0.9 × 0.9 × 0.9). That's why both curves move to the left: packets start failing on a channel that used to be clean enough.

**2\. Uncoded gets hurt more than Hamming.**  
&nbsp;Without coding, a single error anywhere kills the packet. With 4 times more bits there are 4 times more chances for that one error, so uncoded starts failing at about a 4 times cleaner channel. With Hamming, a packet fails only if two errors land in the same small block. That's much rarer, and it gets rare very quickly as the channel improves: halving the noise makes double errors about 4 times less likely. So Hamming needs only about a 2 times cleaner channel to make up for the longer packet.

**3\. So Hamming becomes more worth it.**  
&nbsp;Uncoded falls by more and Hamming by less, so the gap between the two curves grows. For example, at p \= 10⁻³ uncoded recovers about 36% of the long packets, while Hamming still recovers about 99%. The break-even point (where Hamming starts paying for its extra bits) also moves to a lower p. With long packets, coding is already worth it on cleaner channels.

**4\. The cost stays the same.**  
&nbsp;Hamming always sends 7 bits for every 4 data bits, however long the packet is. So the price is fixed at 75% extra, but what you get for it grows with packet length. The one thing to watch: with the same 50% threshold, Hamming stops being usable a bit earlier. Long packets on a very noisy channel still need a stronger code.

**Conclusion** \-&nbsp;  
longer packets hurt both methods, but they hurt uncoded more, so the longer the packet, the more Hamming is worth its fixed 75% cost.

&nbsp;


### Bonus: Hamming(15,11)

Hamming(15,11) uses the same idea as Hamming(7,4) with a bigger block: 4 parity bits protect 11 data bits, and it still corrects one error per block. Because 256 is not divisible by 11, each packet is padded with 8 zero bits to 24 blocks, so 360 bits are sent, against 448 for Hamming(7,4).

![Recovered packets vs. p, with Hamming(15,11) added](figure_bonus.png)

Same simulation and theory as the Task 3 figure, with Hamming(15,11) added (green): markers are the simulation (N = 10,000 packets per p), lines are the theory $[(1-p)^{15} + 15p(1-p)^{14}]^{24}$.

The two codes trade cost against robustness:

- **Cost:** Hamming(15,11) adds only 41% overhead, against 75% for Hamming(7,4).
- **Robustness:** a 15-bit block has 105 pairs of positions where two errors can land (against 21 in a 7-bit block). Since one error is the most either code can fix, a second error in the same block is about 5 times more likely per block with Hamming(15,11).

**At p = 10⁻³, choose Hamming(15,11).** Both codes recover almost all packets (about 99.8–99.9%), because a second error in a block is rare even in a 15-bit block. Hamming(15,11) gives the same result while sending 88 fewer bits per packet.

**At p = 10⁻², choose Hamming(7,4).** Double errors are now common. Hamming(7,4) recovers about 88% of packets, against about 79% for Hamming(15,11), so it loses far fewer packets and needs fewer resends. Its smaller blocks are worth the extra cost.

**Conclusion:** on a clean channel, the cheaper code is enough; on a noisy channel, the more robust code is worth its extra bits.

## Use of AI tools

I used Claude (Anthropic) as an assistant throughout this assignment, including help with writing the code. Before and during the work, I studied the material from the referenced sources (the Wikipedia articles on Hamming(7,4), Hamming codes and the binary symmetric channel, and the 3Blue1Brown video), and used Claude to deepen my understanding of the matrix representation, syndrome decoding and the BSC model.

I did not accept the AI's output as given. I reviewed the code and added my own comments, ran everything myself in Google Colab, and checked that the results matched the theory I had studied; all numbers and figures in this repository come from my own runs. I questioned explanations that were unclear or incomplete and pushed back where I disagreed. For example, I pointed out that a high success ratio alone does not make coding "worth it" at very high error rates, which led to the success-rate threshold used in Question 1. I reviewed and edited the answers to the questions and wrote parts of them in my own words.
