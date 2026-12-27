"""Editable 14-slide narration and layout; figures stay linked to the same source table."""
from figures import (ARMS, BLUE, COLOURS, LABEL, MOTIVATION_SOURCES, SHEET)
from native import (Page, INK, MINT, MUTED, OCHRE, PEACH, PURPLE, RULE,
                    RUST, SANS, SERIF, TEAL, WHITE)

TITLE = "Detecting and Mitigating Model Collapse in Iterative Synthetic Data Training Pipelines for Language Models"
TEST = "reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv"
LOSS = TEST.replace("test_trajectory.csv", "cycle_source_summary.csv")
OUTPUT = TEST.replace("test_trajectory.csv", "output_metrics.csv")
CONFIG = "comparisons/smollm2_sgd_greedy_effects/full.yaml"
CONFIG_MIX = "comparisons/smollm2_sgd_greedy_mixtures/full.yaml"
REPORT = "https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit"
METRICS = "https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit"


def slide(i, title, seconds, role, dark=False):
    return Page(i, title, seconds, role, dark=dark)


def label(p, key, value, x, y, w, colour=MUTED, size=14):
    p.text(key, value, x, y, w, 24, size, colour, bold=True)


def big(p, key, value, x, y, w, colour, size=31):
    p.text(key, value, x, y, w, 52, size, colour, SERIF)


def paragraph(p, key, value, x, y, w, h, size=18, colour=INK):
    p.text(key, value, x, y, w, h, size, colour)


def side_chart(p, figures, key, measure, xlabel="Training cycle"):
    label(p, "measure", measure, 29, 106, 405, size=14)
    p.chart("chart", figures[key], SHEET, 26, 135, 397, 214)
    p.text("axis", xlabel, 25, 339, 398, 24, 13, MUTED, align="CENTER")
    p.line("divider", 441, 118, 441, 350, RULE, .8)


def half_charts(p, f, keys, headings):
    for j, (key, head, x) in enumerate(zip(keys, headings, [25, 369])):
        label(p, "plotheading" + str(j), head, x+3, 105, 318, INK, 16)
        p.chart("plot" + str(j), f[key], SHEET, x, 137, 326, 172.51)
        p.text("axis" + str(j), "Training cycle", x, 304, 326, 22, 13, MUTED, align="CENTER")
    p.line("div", 359.8, 115, 359.8, 308, RULE, .7)


def author(figures):
    pages = []
    p = slide(1, TITLE, 18, "Official project title", True)
    label(p, "course", "UNIVERSITY OF CAMBRIDGE   /   ENGINEERING PART IIB", 36, 38, 640, MINT, 14)
    p.line("accent", 41, 97, 116, 97, MINT, 3)
    p.text("title", TITLE, 35, 115, 650, 180, 36, WHITE, SERIF, spacing=106)
    p.text("author", "Bill Leoutsakos", 36, 307, 608, 38, 23, MINT)
    p.notes("Language models increasingly supply text for training other language models. I studied what happens when that process repeats. I’ll follow one model through ten rounds and ask how much difference human-written text makes.",
            "The title is transcribed verbatim from the first paragraph of the project proposal. The submitted planning form gives the same short title.",
            ["docs/project/Project_Proposal.docx, opening paragraph", "Submitted project planning form, project title"])
    pages.append(p)

    p = slide(2, "AI labs already reuse text and generate more", 53, "Why synthetic training text matters now")
    p.header(size=28)
    paragraph(p, "context", "In 2024, Ilya Sutskever argued that labs had reached the limits of fresh web text.", 29, 63, 663, 40, 18)
    label(p, "reuse_label", "Reusing a training collection", 29, 115, 320, MUTED, 16)
    big(p, "reuse_number", "About two passes", 28, 144, 322, TEAL, 30)
    paragraph(p, "reuse_detail", "SmolLM2-1.7B saw 11 trillion tokens. That was about twice the size of its training collection.", 29, 199, 310, 98, 18)
    p.line("evidence_divider", 361, 120, 361, 284, RULE, .8)
    label(p, "generate_label", "Writing new training examples", 379, 115, 314, MUTED, 16)
    big(p, "generate_number", "Trillions of tokens", 378, 144, 317, RUST, 30)
    paragraph(p, "generate_detail", "Earlier Qwen models wrote textbooks and practice questions for Qwen3. This is synthetic training text.", 379, 199, 314, 98, 18)
    p.line("question_rule", 33, 299, 687, 299, RULE, .8)
    paragraph(p, "project_question", "Can a model keep learning from itself and still predict what people write?", 29, 309, 659, 54, 21)
    p.footer("A token is a small piece of text. Sutskever (NeurIPS 2024), Ben Allal et al. (2025) and Qwen Team (2025).")
    p.notes("In 2024, Ilya Sutskever described the web as having reached peak data for training. Where do you get more examples once you have worked through the text you collected? One option is to read some of it again. Hugging Face trained the larger member of the SmolLM2 family on the equivalent of about two passes over its collection. Another option is to make more examples. The Qwen team used earlier models to write trillions of tokens for Qwen3, including textbooks and practice questions. That is synthetic training text. My project asks what happens when the same model repeatedly supplies its own training examples. Can it still predict what people write?",
            "Sutskever gave the peak-data assessment in his NeurIPS 2024 Test of Time talk, around 8:20–9:00. Ben Allal et al., §4, report 11 trillion training tokens for SmolLM2-1.7B and approximately two epochs over their collected datasets. Its mixture changes across stages, so individual sources receive different amounts of reuse. This measures exposure to one team’s collection. The Qwen3 report, §3.1, describes 36 trillion total pretraining tokens, including trillions synthesised by the Qwen2.5 family. It reports machine-assisted extraction of existing documents separately. For context on newer web material, Russell et al. report that a detector labelled 31.1% of tokens in their August 2026 FineWeb-filtered crawl sample as AI-generated. That estimate applies to the sampled text and includes detector uncertainty. Published stock estimates depend on access, filtering and assumptions about useful repetition. Industry use of generated text and reuse of selected collections are already documented.",
            [MOTIVATION_SOURCES["peak_data_talk"], MOTIVATION_SOURCES["smollm2_recipe"], MOTIVATION_SOURCES["qwen3_recipe"], MOTIVATION_SOURCES["filtered_web_2026"], MOTIVATION_SOURCES["public_text_stock"]])
    pages.append(p)

    p = slide(3, "We change who writes the ending", 61, "A controlled test of learning from earlier model outputs")
    p.header()
    paragraph(p, "runs", "Five copies of one model read the same openings and predict the next word.", 29, 63, 661, 40, 18)
    label(p, "openinglabel", "One opening (illustrative)", 29, 108, 327, MUTED, 14)
    p.text("opening", "“When it rained, Maya opened her …”", 29, 132, 340, 59, 18, INK, SERIF)
    label(p, "original", "Keep the original ending", 29, 184, 326, TEAL, 15)
    paragraph(p, "humanquote", "“umbrella and hurried home.”", 29, 207, 333, 32, 18)
    label(p, "generated", "Or let the current model finish it", 29, 243, 327, RUST, 15)
    paragraph(p, "modelquote", "“bag to look for her raincoat.”", 29, 265, 335, 34, 18)
    p.line("divider", 375, 113, 375, 295, RULE, .8)
    label(p, "mixture", "One round at 50% synthetic", 391, 106, 295, INK, 17)
    p.line("humanbar", 397, 149, 539, 149, TEAL, 7)
    p.line("modelbar", 541, 149, 683, 149, RUST, 7)
    p.text("humann", "5,000", 391, 161, 142, 37, 25, TEAL, SERIF)
    p.text("modeln", "5,000", 537, 161, 147, 37, 25, RUST, SERIF)
    p.text("humancap", "original endings", 391, 198, 142, 27, 15, INK)
    p.text("modelcap", "generated endings", 537, 198, 154, 27, 15, INK)
    paragraph(p, "loop", "Train on the mix. The updated model writes endings for the next round of fresh passages. Repeat for ten rounds.", 391, 231, 301, 76, 16)
    p.line("testrule", 33, 312, 687, 312, RULE, .8)
    paragraph(p, "test", "After each round, test on the same unseen human text. Lower perplexity means the model found the writer’s words easier to predict.", 29, 317, 661, 51, 17)
    p.footer("Percentages count the new endings in this experiment. Our starting model already trained on synthetic text.")
    p.notes("When it rained, Maya opened her … What word did you expect? The original author might have written umbrella. A model could equally continue with bag. We start with five copies of SmolLM2-135M, which already learnt from some synthetic text during its original training. Here the percentages describe what we feed it next. At fifty percent, five thousand out of ten thousand fresh passages keep their original ending. For the other five thousand, this run’s current model writes an ending. We train on those endings and use the updated model to write the next round’s examples. We do that ten times. Each round ends with the same unseen human passages. Lower perplexity means the model placed more probability on the words the writers actually used. First, the run that keeps every original ending.",
            "Both quoted endings are constructed illustrations. Ben Allal et al., §6, describe a 2-trillion-token pretraining run for SmolLM2-135M that incorporates Cosmopedia, a collection of model-generated material. The larger 1.7B model supplied the two-pass example on the preceding slide. The 0% label on the next graph means all 10,000 new target continuations in each experimental cycle are original FineWeb-Edu text. All five arms use the same ten fresh chunks, 64-token openings and 64 scored continuation tokens. Within each arm, the preceding checkpoint supplies greedy continuations and initialises the next round of training. The generated shares are 0%, 50%, 80%, 99% and 100%. Stochastic gradient descent (SGD) adjusts the model after each small group of examples. We use one epoch per round, a fixed learning rate of 0.01, seed 42 and FP32. The complete real test has 7,303 pairs and 467,392 scored tokens. Perplexity is exp(mean token negative log-likelihood). ‘Human’ identifies the original FineWeb-Edu continuation. Individual authorship is unlabelled.",
            [CONFIG, CONFIG_MIX, TEST, MOTIVATION_SOURCES["smollm2_recipe"]])
    pages.append(p)

    builds = [
        ("Human-only training stays near 18", "Every run starts at 17.96. With human endings throughout, it finishes at 17.73.", 37,
         "Start with the reference run in green. Cycle zero is the pretrained model. The left panel leaves room for the largest result we will see. The right panel enlarges the narrow band from 16 to 26. Both show exactly the same data. With all the endings written by people, the line stays near 18 for ten cycles. That gives us a reference for what happens with this optimiser, data schedule and learning rate."),
        ("Fully synthetic training reaches 1,409", "The prompts stay the same. Now the model writes every ending.", 36,
         "Now add the opposite extreme in rust. The prompts are still human-written, but every training target comes from the model trained in the previous round. These models find the same held-out human endings much harder to predict. By cycle ten the perplexity is 1,408.61. The green line hardly moves on this scale. What would happen if we restored just a small amount of original text?"),
        ("Even 1% human text changes the trajectory", "Final perplexity is 164.41, compared with 1,409 for fully synthetic training.", 45,
         "The purple line adds one human ending per hundred examples. That small change brings the final value down from about fourteen hundred to one hundred and sixty-four. It still oscillates and ends over nine times the starting perplexity. So the change is substantial and incomplete. The score tells us that real-text prediction deteriorated. The generated outputs later in the talk give us another way to look at that deterioration."),
        ("At 80% synthetic, the peak is 24.17", "The peak comes in cycle two. By cycle ten, perplexity is 19.71.", 30,
         "At eighty percent generated endings, look to the right-hand panel. The ochre line peaks at 24.17 at cycle two, rebounds briefly later on and ends at 19.71. That transient peak would be hard to see on the full-scale plot. The last point is still above the green human-only run. With more human examples, the trajectory changed shape as well as size."),
        ("A 50/50 mix finishes close to its start", "At cycle ten, perplexity is 18.59 for the equal mix and 17.73 for human-only training.", 38,
         "Finally add the blue line, with half of the endings generated. It finishes at 18.59, much closer to its starting point than the 99 percent mixture. The green and blue lines are almost indistinguishable on the full scale. The enlarged view shows the small difference. To understand why 50 and 99 percent give such different results, we can open up the training loss and look at which kinds of endings were hard to predict."),
    ]
    for n, (title, subtitle, seconds, narration) in enumerate(builds, 1):
        p = slide(n+3, title, seconds, "Progressive SGD trajectory")
        p.header(size=28)
        paragraph(p, "sub", subtitle, 29, 66, 659, 41, 17)
        half_charts(p, figures, ["full" + str(n), "zoom" + str(n)],
                    ["Real-test perplexity   ·   full range", "Real-test perplexity   ·   close-up"])
        label(p, "legendtitle", "Synthetic share", 29, 331, 122, MUTED, 14)
        for j, arm in enumerate(ARMS[:n]):
            p.legend("arm" + str(j), 164 + 100*j, 332, LABEL[arm], COLOURS[arm], 90)
        p.footer("SmolLM2-135M  ·  Complete held-out human test  ·  Lower perplexity is better")
        p.notes(narration, "The new line is " + LABEL[ARMS[n-1]] + " synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.",
                [TEST, CONFIG, CONFIG_MIX])
        pages.append(p)

    p = slide(9, "The model learns its own endings easily", 58, "Loss conditioned on target source")
    p.header(size=28)
    paragraph(p, "sub", "Training loss per token, measured separately on human and generated endings.", 29, 66, 665, 37, 18)
    half_charts(p, figures, ["loss_mixed99", "loss_mixed50"], ["99% synthetic   ·   nats per token", "50% synthetic   ·   nats per token"])
    p.legend("human", 123, 330, "Human-written ending", TEAL, 197)
    p.legend("generated", 374, 330, "Generated ending", RUST, 194, "DASH")
    p.footer("Each curve averages loss over tokens from its own source  ·  Lower loss means easier prediction")
    p.notes("Now look at the targets the model actually trained on. Green is the average loss on human endings. The dashed rust line is the average on generated endings. Both panels use the same scale. In the 99 percent mixture, the generated loss falls to 0.06 nats per token while the human loss rises to 5.33. In the equal mixture, the final losses are 0.21 and 2.92. The model comes to predict its own writing easily. How much of the total training loss is left for the human examples to contribute?",
            "These are source-conditioned per-token negative log-likelihoods across each training cycle. The denominator for each curve is the number of scored tokens from that source. Dividing the report’s corpus-weighted source contribution by its source token fraction recovers the source-conditioned mean. There are 64 scored tokens per example. All 20 pairs of means are cross-checked against independently reconstructed per-token losses.",
            [LOSS, "presentations/2026-11-17_research-story/data/sgd_diagnostics.csv"])
    pages.append(p)

    p = slide(10, "A few human examples carry much of the loss", 46, "Weighted loss evidence")
    p.header(size=27)
    paragraph(p, "sub", "Human share of the mean batch training loss, across the ten cycles.", 29, 65, 661, 38, 18)
    side_chart(p, figures, "loss_share", "Human loss share (%)")
    big(p, "almosthalf", "49.1%", 458, 127, 217, PURPLE, 34)
    paragraph(p, "almosthalftext", "of loss from just 1% human examples at cycle ten.", 460, 179, 220, 70, 17)
    big(p, "almostall", "93.3%", 458, 242, 220, BLUE, 33)
    paragraph(p, "almostalltext", "of loss from the human half of the 50/50 mix.", 460, 293, 223, 62, 17)
    p.legend("m99", 187, 107, "99% synthetic", PURPLE, 119)
    p.legend("m50", 306, 107, "50% synthetic", BLUE, 126)
    p.footer("The 79 batches receive equal weight per cycle  ·  At 99% synthetic, pooling all tokens gives 47.5%")
    p.notes("This time I preserve each source’s weight in a training batch. In the 99 percent synthetic run the real share grows from 6.5 percent of the loss in cycle one to 49.1 percent in cycle ten. In the fifty-fifty run it reaches 93.3 percent. This measures how the training objective is divided. Estimating which update helped on held-out text requires a separate intervention. The next question is what these trained models actually write.",
            "Real share of mean batch loss = sum of batch-weighted real loss components divided by the sum of total batch losses. All 79 steps receive equal weight: 78 full batches of 128 and one of 16. Pooling the scored tokens across the entire cycle instead produces 47.46% at 99% synthetic. Loss magnitude, gradient norm and beneficial held-out influence are distinct.",
            [LOSS, METRICS])
    pages.append(p)

    p = slide(11, "The 50/50 model repeats itself more often", 50, "Within-answer repetition")
    p.header(size=28)
    paragraph(p, "sub", "Each checkpoint writes a 64-token answer to the same 256 prompts.", 29, 65, 665, 38, 18)
    side_chart(p, figures, "repetition", "Repeated four-token windows (%)")
    big(p, "delta", "33.2% → 46.3%", 455, 141, 241, BLUE, 26)
    paragraph(p, "deltaex", "A four-token window counts as a repeat if that sequence has already appeared in the same answer.", 456, 195, 233, 118, 19)
    for j, a in enumerate(["real", "mixed50", "mixed99"]):
        p.legend("r" + str(j), 459 + j*73, 316, LABEL[a], COLOURS[a], 70)
    p.footer("Legend shows the synthetic share  ·  Greedy generation  ·  Each repeated occurrence is counted")
    p.notes("Perplexity was close to its starting point in the equal mix. Its writing still changed. To measure this, slide a four-token window across each answer and count a repeat whenever that sequence already appeared earlier in the same answer. With the pretrained model, 33.2 percent of windows repeat. By cycle ten the figure is 31.2 percent for all-human training, 46.3 percent for fifty-fifty and 58.8 percent for the 99 percent synthetic model. These are the same prompts and the same greedy decoding rule at every checkpoint.",
            "Fixed set of 256 validation prompts, one 64-token greedy continuation per prompt. Each answer has 61 four-token windows. Its excess repeat rate is (61 − unique four-gram types in that answer) / 61. The graph averages this quantity over the answers. The held-out perplexity score uses a separate real test set. Three representative measured runs are shown.",
            [OUTPUT, TEST, CONFIG, CONFIG_MIX, METRICS])
    pages.append(p)

    p = slide(12, "Entropy tells a different story at two scales", 48, "Pooled and within-answer token entropy")
    p.header(size=27)
    paragraph(p, "sub", "How widely are tokens distributed across the set and within a single answer?", 29, 65, 660, 38, 18)
    side_chart(p, figures, "entropy", "Change from the pretrained model (nats)", "Synthetic share of training examples")
    p.legend("pooled", 455, 140, "All answers pooled", TEAL, 223)
    p.legend("within", 455, 170, "Within each answer", OCHRE, 223)
    label(p, "focus", "At 50% synthetic", 452, 223, 231, MUTED, 15)
    paragraph(p, "ex", "Pooled entropy rises by 0.16 nats. Mean entropy within an answer falls by 0.13.", 452, 253, 237, 93, 19)
    p.footer("Empirical token entropy  ·  Cycle ten minus cycle zero  ·  Positive values indicate greater diversity")
    p.notes("Entropy measures how spread out the frequencies of the observed tokens are. I can compute it once on all the generated tokens pooled together, or compute it separately inside each answer and average. Look at the 50 percent pair of bars. The pooled measure rises by 0.16 nats, even as the average answer’s entropy falls by 0.13. The vocabulary can therefore look more varied in aggregate while the writing inside an individual answer becomes more concentrated. At 99 and 100 percent, both measures are below their starting values.",
            "Empirical unigram Shannon entropy uses natural logarithms and frequencies of the emitted tokens. Pooled entropy uses 16,384 tokens. Within-answer entropy averages 256 separate empirical entropies over 64-token outputs. Pretrained levels are 5.8922 pooled and 3.0568 mean within. This is distinct from the entropy of the model’s predictive probability distribution. Reported values reflect a fixed model tokenizer and greedy decoder.",
            [OUTPUT, METRICS])
    pages.append(p)

    p = slide(13, "The most synthetic runs reuse short sequences", 41, "Distinct-2 and distinct-3")
    p.header(size=27)
    paragraph(p, "sub", "Distinct-2 and distinct-3 count unique token pairs and triples across all generated answers.", 29, 65, 665, 43, 17)
    side_chart(p, figures, "distinct", "Unique sequences / all occurrences (%)", "Synthetic share of training examples")
    p.legend("d2", 455, 139, "Distinct-2  ·  token pairs", BLUE, 239)
    p.legend("d3", 455, 170, "Distinct-3  ·  token triples", PURPLE, 245)
    label(p, "focus", "99% and 100% synthetic", 452, 226, 236, MUTED, 15)
    paragraph(p, "ex", "Both end near 27% for pairs and 36% for triples, despite very different real-test perplexities.", 452, 257, 237, 100, 18)
    p.footer("Cycle-ten greedy outputs  ·  Pretrained reference 39.2% for pairs and 55.4% for triples")
    p.notes("Finally, take adjacent pairs or triples of tokens within each generated answer. Pool the occurrences across answers and divide the number of distinct sequences by the total number observed. Higher values mean more distinct sequences per occurrence. The two most synthetic runs finish very close together, at about 27 percent for pairs and 36 percent for triples. Yet their real-test perplexities were 164 and 1,409. These two measures capture different aspects of the change. Distinctness complements the evidence about loops inside an answer.",
            "Distinct-2 and distinct-3 pool types over answers while forming windows within answer boundaries only. Denominators are 256 × 63 for bigrams and 256 × 62 for trigrams. Categories are the five recorded mixture settings at cycle 10. The underlying 99%/100% differences are small and do not imply strictly monotonic changes.",
            [OUTPUT, TEST, METRICS])
    pages.append(p)

    p = slide(14, "What the 50/50 model reveals", 39, "Conclusion", True)
    p.header(size=32)
    paragraph(p, "lead", "After ten cycles, it could still predict human text about as well as it did at the start. Its own writing had become more repetitive.", 29, 77, 656, 79, 22, WHITE)
    p.line("divider", 349, 177, 349, 284, "#70948A", .8)
    big(p, "ppl", "17.96 → 18.59", 29, 181, 310, MINT, 32)
    paragraph(p, "ppllab", "Perplexity on held-out human text", 30, 240, 301, 52, 17, WHITE)
    big(p, "rep", "33.2% → 46.3%", 374, 181, 316, PEACH, 32)
    paragraph(p, "replab", "Repeated four-token windows within an answer", 375, 240, 308, 54, 17, WHITE)
    paragraph(p, "scope", "One model, one seed, ten cycles. Would the same pattern persist with a different seed or a longer run?", 29, 303, 655, 55, 17, MINT)
    p.footer("SmolLM2-135M  ·  FineWeb-Edu  ·  Constant-rate SGD  ·  Greedy generation")
    p.notes("The equal mix is the result I would remember. Over ten cycles it kept real-test prediction close to its starting value, but it produced many more repeated phrases. Looking at only one score would miss that change. The fully synthetic run deteriorated much more sharply on real text, and adding just one percent human endings made a substantial difference in this experiment. With one model, one seed and ten cycles, the next test is whether the equal-mixture pattern recurs with other seeds and persists for longer.",
            "Start and end numbers on this slide refer to the pretrained and cycle-10 mixed50 checkpoints. The full-test and output metrics were computed on different held-out prompt sets. Results do not establish a generally safe fraction or permanent stability.",
            [TEST, OUTPUT, CONFIG_MIX, REPORT])
    pages.append(p)
    return pages

