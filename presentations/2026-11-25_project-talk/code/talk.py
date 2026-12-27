"""Narration and native layouts for the Cambridge project talk."""
import importlib.util
import json

from figures import BLUE, EDITION, OCHRE, PRIOR, PURPLE, RUST, SHEET, TEAL, make_tables
from native import Page, INK, MINT, MUTED, NIGHT, RULE, SERIF, WHITE, element_position, paint, pt, solid

PREVIOUS = EDITION.parent / "2026-11-23_sgd-mixtures/code/talk.py"
spec = importlib.util.spec_from_file_location("november23_talk", PREVIOUS)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
TITLE, TEST, LOSS, OUTPUT = previous.TITLE, previous.TEST, previous.LOSS, previous.OUTPUT
CONFIG, CONFIG_MIX, METRICS = previous.CONFIG, previous.CONFIG_MIX, previous.METRICS
SOURCES = {
    "Sutskever, NeurIPS Test of Time talk, December 2024 (8:20–9:00)": "https://www.youtube.com/watch?v=WQQdd6qGxNs&t=500s",
    "OpenAI Data Partnerships, November 2023": "https://openai.com/index/data-partnerships/",
    "Dario Amodei, Dwarkesh Podcast, August 2023 (6:12 and 10:06)": "https://www.dwarkesh.com/p/dario-amodei",
    "Google DeepMind, AlphaGeometry, January 2024": "https://deepmind.google/blog/alphageometry-an-olympiad-level-ai-system-for-geometry/",
    "Silver and Sutton, Welcome to the Era of Experience, 2025, p. 1": "https://storage.googleapis.com/deepmind-media/Era-of-Experience%20/The%20Era%20of%20Experience%20Paper.pdf",
    "Shumailov et al., Nature 2024": "https://doi.org/10.1038/s41586-024-07566-y",
    "Hugging Face, FineWeb-Edu dataset card": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
    "Hugging Face, SmolLM2-135M model card": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M",
    "Ben Allal et al., SmolLM2, §6 on small models": "https://arxiv.org/html/2502.02737#S6",
    "Hugging Face, Perplexity of fixed-length models": "https://huggingface.co/docs/transformers/perplexity",
    "Villalobos et al., Will we run out of data?, ICML 2024": "https://proceedings.mlr.press/v235/villalobos24a.html",
    "Li et al., A Diversity-Promoting Objective Function for Neural Conversation Models, NAACL 2016": "https://aclanthology.org/N16-1014/",
}
PUBLIC = [f"{name} — {url}" for name, url in SOURCES.items()]
NEXT_TERM_PAPERS = {
    "Gerstgrasser et al., Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data (2024)": "https://arxiv.org/abs/2404.01413",
    "Maini et al., Rephrasing the Web (ACL 2024)": "https://aclanthology.org/2024.acl-long.757/",
    "Niklaus et al., How Can We Synthesize High-Quality Pretraining Data? (2026 preprint)": "https://arxiv.org/abs/2604.13977",
    "Penedo et al., The FineWeb Datasets, section 3.6 on heuristic filters (NeurIPS 2024)": "https://arxiv.org/html/2406.17557#S3.SS6",
    "Wettig et al., QuRating (ICML 2024)": "https://proceedings.mlr.press/v235/wettig24a.html",
    "Jiao and Xiong, Effective Synthetic Data Curation Requires Group-Level Signals (2026 preprint)": "https://arxiv.org/abs/2610.00779",
}
SOURCES.update(NEXT_TERM_PAPERS)
TIMES = [15, 33, 39, 49, 61, 51, 33, 23, 26, 20, 26, 42, 55, 53, 46, 28]
GREEDY_EXAMPLE_PERCENTAGES = (("now", 50), ("still", 25), ("part", 15), ("all others", 10))


def title_page(i, title, role, size=29):
    p = Page(i, title, TIMES[i-1], role)
    p.header(size=size)
    return p


def txt(p, key, value, x, y, w, h, size=18, colour=INK, **style):
    return p.text(key, value, x, y, w, h, size, colour, **style)


def caption(p, key, value, x, y, w, colour=MUTED, size=15):
    return txt(p, key, value, x, y, w, 26, size, colour, bold=True)


def motivation():
    p = title_page(2, "Why train on synthetic text?", "Human-written text as a limited training resource", 30)
    txt(p, "quote", "“We have but one internet.”", 28, 78, 296, 112, 34, TEAL, font=SERIF)
    txt(p, "credit", "Ilya Sutskever, NeurIPS 2024", 29, 168, 295, 32, 15, MUTED)
    txt(p, "concern", "Labs may be running short of fresh human-written text on the public web.", 29, 211, 293, 77, 18)
    p.line("divider", 335, 84, 335, 280, RULE, .8)
    caption(p, "model_label", "Another source of training examples", 354, 88, 339, RUST, 17)
    txt(p, "model_text", "Give a language model the start of a passage and ask it to finish. The ending it writes is synthetic text.", 354, 130, 335, 133, 21)
    p.line("question_rule", 33, 295, 687, 295, RULE, .8)
    txt(p, "question", "What might the next model miss if it learns from those endings?", 29, 311, 659, 49, 21)
    p.footer("Estimates of the supply of public human-written text  ·  Villalobos et al., ICML 2024")
    p.notes("In 2024, Ilya Sutskever put the problem simply. We have but one internet. As training runs grow, finding enough fresh text written by people gets harder. A language model offers another source. We can give it the opening of a passage and ask it to finish. That ending is synthetic text. Now imagine using those endings to train the next model. Which parts of human writing might it start to miss?",
            "Sutskever expressed this assessment in his 2024 NeurIPS Test of Time talk. Villalobos et al. estimate the stock of publicly available human-generated text under stated scaling and access assumptions. For discussion, OpenAI sought data partnerships, Anthropic’s Dario Amodei described a potential constraint and expected other sources to help, and Google DeepMind generated training examples in proof-based geometry. These examples illustrate different pressures on access and supply.",
            [PUBLIC[0], PUBLIC[10], *PUBLIC[1:5]])
    return p


def collapse():
    p = title_page(3, "What is model collapse?", "Loss of rare patterns and the signs measured in this experiment", 30)
    txt(p, "definition", "Omissions can build up when models train on earlier models’ writing. Later models may lose original patterns, often the rarest first.", 29, 68, 660, 76, 21)
    p.line("example_rule", 33, 138, 687, 138, RULE, .8)
    caption(p, "example", "Imagine 100 descriptions of how to reach a village", 29, 143, 661, size=16)
    caption(p, "first", "People’s descriptions", 29, 173, 263, TEAL, 15)
    txt(p, "real", "95 by road\n5 by ferry", 29, 197, 277, 75, 24, INK, font=SERIF)
    p.line("arrow", 308, 227, 351, 227, MUTED, 1.3, arrow=True)
    caption(p, "next", "One possible model-written batch", 376, 173, 319, RUST, 15)
    txt(p, "synth", "100 by road\n0 by ferry", 376, 197, 305, 75, 24, INK, font=SERIF)
    p.line("measure_rule", 33, 270, 687, 270, RULE, .8)
    txt(p, "meaning", "We look for several signs across training cycles", 29, 276, 660, 41, 16, MUTED, bold=True)
    txt(p, "output_sign", "More repeated token pairs and triples in generated text", 29, 303, 415, 30, 17)
    txt(p, "output_measure", "Lower Distinct-2 and Distinct-3", 445, 303, 249, 30, 17, TEAL, bold=True)
    txt(p, "prediction_sign", "Worse predictions on the same unseen real passages", 29, 331, 415, 30, 17)
    txt(p, "prediction_measure", "Higher perplexity", 445, 331, 249, 30, 17, TEAL, bold=True)
    p.footer("Illustrative counts  ·  Model collapse definition from Shumailov et al., Nature (2024)")
    p.notes("Imagine five of these hundred descriptions mention the ferry. If a model writes a batch that only mentions the road, the next model gets no ferry examples. Over generations, omissions like this can build up. We look for several signs together. Do the model’s endings repeat the same pairs or triples of tokens more often? Distinct-2 and Distinct-3 fall when that happens. Does the model find real text harder to predict? Perplexity rises when it gives the actual next tokens lower probabilities.",
            "Model collapse has no universally accepted diagnostic metric or cutoff. Errors, biases and omissions can carry forward across generations of training. The ferry counts illustrate how a rare feature of the original distribution could disappear. We infer trends from comparisons across checkpoints and with the all-original training run. For output diversity, the model writes 64-token endings for the same 256 prompts. The Distinct-2 and Distinct-3 scores count different token pairs and triples across those endings, divided by their respective numbers of positions. The experiment also counts repeated four-token phrases within each ending. For predictive performance, we measure perplexity on the original endings of the same 7,303 held-out web passages. A drop in output diversity and a rise in perplexity can differ in size or appear at different times. These tests measure phrase variety and next-token prediction. A direct test of rare-feature loss would also track the frequencies or probabilities of prespecified rare features.",
            [PUBLIC[5], PUBLIC[11], TEST, OUTPUT, METRICS, "model_collapse/science/metrics.py"])
    return p


def design():
    ex = json.loads((EDITION / "data/paired_example.json").read_text())["excerpt"]
    p = title_page(4, "Who writes the second half of each passage?", "Model, dataset, original and generated endings", 28)
    caption(p, "modelname", "SmolLM2-135M", 29, 67, 300, TEAL, 16)
    txt(p, "modeldetail", "Hugging Face’s pretrained language model with 135 million adjustable weights.", 29, 92, 306, 56, 16)
    caption(p, "dataname", "FineWeb-Edu", 361, 67, 329, TEAL, 16)
    txt(p, "datadetail", "English web pages selected for educational content. Each opening comes from here.", 361, 92, 333, 56, 16)
    p.line("midrule", 33, 149, 687, 149, RULE, .8)
    caption(p, "openinglab", "First 64 tokens (pieces of text)", 29, 159, 267, MUTED, 15)
    txt(p, "opening", "“… " + ex["opening"] + "”", 29, 189, 267, 99, 19, INK, font=SERIF)
    p.line("arrow", 302, 225, 337, 225, MUTED, 1.2, arrow=True)
    caption(p, "originallab", "Real  ·  keep the next 64 tokens", 350, 156, 343, TEAL, 15)
    txt(p, "original", "“" + ex["original"] + " …”", 350, 181, 342, 58, 17, INK, font=SERIF)
    caption(p, "syntheticlab", "Synthetic  ·  previous model writes 64 tokens", 350, 236, 345, RUST, 15)
    txt(p, "synthetic", "“" + ex["generated"] + " …”", 350, 261, 342, 38, 17, INK, font=SERIF)
    p.line("looprule", 33, 298, 687, 298, RULE, .8)
    txt(p, "cycle", "In a 50/50 set of 10,000 passages, 5,000 keep their original ending and the model writes 5,000. The opening gives context. We train on the 64 ending tokens.", 29, 306, 660, 62, 17)
    p.footer("Actual excerpts from one training row in cycle 3  ·  At every mixture, the first 64 tokens are original")
    p.notes("We use Hugging Face’s pretrained SmolLM2, a small language model, and English web passages from FineWeb-Edu. A token is a word or part of a word. Each opening is 64 tokens. Here is the end of one: a railway line ran to Warcop from Appleby but, no longer used, is … The recorded ending says derelict. The model wrote now a railway station. Both are actual excerpts. Real means we keep the next 64 tokens on the web page. Synthetic means this run’s model supplies 64 new tokens from that same opening. At fifty percent, five thousand endings come from each source. Let’s follow the model’s first few choices in that railway example.",
            "The example is zero-based row 9 of the actual cycle-3 99%-synthetic training input. The cycle-2 checkpoint wrote the generated ending. The two branches show alternative targets for the same opening; the run trained on only its assigned ending. The excerpts are shortened verbatim. The archived example records token IDs, selection and file hashes. The bank uses the sample-10BT configuration of FineWeb-Edu. Original means sourced from the web corpus; individual human authorship is unverified. SmolLM2-135M is an open-weight causal language model and its original pretraining included synthetic material. Each arm saw the same ten fresh sets of 10,000 rows. The generated fraction was 0%, 50%, 80%, 99% or 100%. Greedy decoding chose the highest-probability token at each step. We trained one epoch per cycle on the 64-token endings with constant-rate SGD (0.01), FP32 and seed 42. The opening supplies context on every row.",
            [PUBLIC[6], PUBLIC[7], PUBLIC[8], CONFIG, CONFIG_MIX, "data/paired_example.json (this edition)", "code/example.py (matched-array verification)"])
    return p


def training():
    p = title_page(5, "How does the model choose its next token?", "Greedy decoding and the ten-cycle SGD training method", 29)
    caption(p, "opening_label", "End of the 64-token opening", 29, 65, 270, MUTED, 15)
    txt(p, "opening_tail", "“… no longer\nused, is”", 29, 96, 145, 78, 22, INK, font=SERIF)
    p.line("input_arrow", 163, 133, 187, 133, MUTED, 1.3, arrow=True)

    model_label = "Transformer\nSmolLM2-135M"
    model = txt(p, "transformer", model_label, 193, 99, 129, 68, 18, WHITE, bold=True, align="CENTER",
                spans=[(12, len(model_label), {"fontSize": {"magnitude": 15, "unit": "PT"},
                                               "bold": False, "foregroundColor": paint(MINT)})])
    p.requests.append({"updateShapeProperties": {"objectId": model, "shapeProperties": {
        "shapeBackgroundFill": solid(NIGHT), "outline": {"propertyState": "NOT_RENDERED"},
        "contentAlignment": "MIDDLE"}, "fields": "shapeBackgroundFill,outline,contentAlignment"}})
    p.requests.append({"updatePageElementAltText": {"objectId": model, "title": "SmolLM2 transformer",
        "description": "SmolLM2 reads the complete input and assigns probabilities to the possible next tokens."}})
    p.line("output_arrow", 327, 133, 355, 133, MUTED, 1.3, arrow=True)

    caption(p, "probability_title", "Illustrative next-token probabilities", 362, 62, 330, INK, 16)
    baseline = 192
    centres = (405, 482, 558, 644)
    for i, ((token, percent), centre) in enumerate(zip(GREEDY_EXAMPLE_PERCENTAGES, centres, strict=True)):
        height = 1.60 * percent
        top = baseline - height
        box = [centre - 19, top, 38, height]
        fill = (RUST, "#88A49D", "#88A49D", "#BDCCC6")[i]
        bar = p._id(f"bar_{i}")
        p.requests.extend([
            {"createShape": {"objectId": bar, "shapeType": "RECTANGLE",
                             "elementProperties": element_position(p.id, *box)}},
            {"updateShapeProperties": {"objectId": bar, "shapeProperties": {
                "shapeBackgroundFill": solid(fill), "outline": {"propertyState": "NOT_RENDERED"}},
                "fields": "shapeBackgroundFill,outline"}},
            {"updatePageElementAltText": {"objectId": bar, "title": token,
                                          "description": f"Illustrative probability of {percent} percent."}},
        ])
        p.items.append({"id": bar, "type": "shape", "box_pt": box})
        colour = RUST if i == 0 else INK
        txt(p, f"pct_{i}", f"{percent}%", centre - 34, top - 25, 68, 25, 15, colour,
            bold=(i == 0), align="CENTER")
        txt(p, f"word_{i}", token, centre - 43, baseline + 1, 86, 29, 16, colour,
            bold=(i == 0), align="CENTER")
    p.line("bar_baseline", 369, baseline, 687, baseline, MUTED, .7)
    txt(p, "choice", "Greedy decoding picks the top token, “now”.", 363, 225, 330, 30, 16, RUST, bold=True)

    caption(p, "next_label", "Next input", 29, 179, 167, MUTED, 15)
    next_input = "“… no longer used, is now”"
    first = next_input.index("now")
    txt(p, "next_input", next_input, 29, 201, 265, 39, 19, INK, font=SERIF,
        spans=[(first, first + 3, {"foregroundColor": paint(RUST), "bold": True})])
    p.line("feedback_across", 282, 220, 303, 220, MUTED, 1.1)
    p.line("feedback_up", 303, 220, 303, 171, MUTED, 1.1, arrow=True)
    txt(p, "repeat", "Repeat until the model adds 64 tokens.", 29, 232, 323, 27, 15)
    p.line("measure_rule", 33, 266, 687, 266, RULE, .8)

    caption(p, "mixes_label", "Five mixtures over ten cycles", 29, 271, 323, TEAL, 16)
    txt(p, "mixes", "Five copies share 10,000 fresh openings per cycle. Each writes 0%, 50%, 80%, 99% or 100% of its endings.", 29, 297, 319, 70, 16)
    caption(p, "learn_title", "Stochastic gradient descent (SGD)", 365, 271, 327, TEAL, 16)
    txt(p, "learn_text", "Make one pass at a fixed learning rate of 0.01. The updated model writes the next cycle’s endings.", 365, 297, 326, 70, 16)
    p.footer("Track loss by source. After each cycle, score original endings and measure variety in 256 endings the model writes.")
    p.notes("Look at the last words of the railway opening. SmolLM2 is a transformer. It reads all 64 tokens and assigns a probability to each possible next token. The bars show example probabilities. “Now”, “still” and “part” could all continue this sentence. Greedy decoding picks the most likely token. In the recorded run that was “now”. We add it to the opening and ask again. The next choice was “a”, then “railway”. We repeat until the model has written 64 tokens. Each cycle, five copies get the same ten thousand fresh openings and generate different shares of endings. Each copy trains once on its mix, at a fixed learning rate of 0.01. The updated model writes the next cycle’s endings. How well can it still predict original text?",
            "Every run continues the same Hugging Face SmolLM2-135M pretrained checkpoint. Each cycle uses a fresh set of 10,000 matched FineWeb-Edu rows shared across runs. Each 64-token opening supplies context. A row has exactly one 64-token target, original or generated by that run’s own preceding checkpoint using greedy decoding before any SGD updates begin. Only ending tokens enter the mean negative log-likelihood. Plain constant-rate SGD uses a learning rate of 0.01, seed 42, FP32 and microbatches of 32. Each cycle includes 78 full effective batches of 128 and one of 16, giving 790 updates per run. The updated weights initialise the next cycle. We evaluate the common pretrained checkpoint at cycle 0 and the trained checkpoints at cycles 1–10. The decoder uses one beam and no sampling, with repetition penalty 1.0. At each step it appends the highest-probability eligible next token and recomputes the distribution for the longer sequence. The archived railway continuation starts with the tokens “ now”, “ a” and “ railway”. Its generation archive stores selected tokens. The four bar heights and the two named alternatives illustrate a possible distribution. “All others” combines the remaining vocabulary. Each named choice, including its leading space, is one token under the saved tokenizer. We use the same greedy procedure to generate 64-token endings for 256 fixed validation openings, one from each of 256 documents. Test perplexity uses a separate collection of original endings.",
            [CONFIG, CONFIG_MIX, "runs/20261114T001352Z-full-completion64-mixtures/config.json", "runs/20261114T150912Z-full-completion64-mixtures/config.json", "data/smollm2_completion64_v2/manifest.json", "model_collapse/workflow/completion.py", "model_collapse/completion_data.py", "data/paired_example.json", "model_collapse/science/decoding.py", PUBLIC[7], TEST, LOSS, OUTPUT])
    return p


def scoring():
    p = title_page(6, "How well does the model predict real endings?", "Mathematical definition of the complete-test perplexity", 28)
    txt(p, "source_count", "1,000", 29, 55, 170, 39, 26, TEAL, font=SERIF)
    txt(p, "source_label", "FineWeb-Edu documents\nset aside for testing", 29, 90, 200, 48, 15)
    p.line("to_eligible", 214, 81, 235, 81, MUTED, 1.1, arrow=True)
    txt(p, "eligible_count", "983", 250, 55, 170, 39, 26, TEAL, font=SERIF)
    txt(p, "eligible_label", "documents long enough\nfor a 128-token passage", 250, 90, 200, 48, 15)
    p.line("to_passages", 441, 81, 462, 81, MUTED, 1.1, arrow=True)
    txt(p, "passage_count", "7,303", 475, 55, 185, 39, 26, TEAL, font=SERIF)
    txt(p, "passage_label", "non-overlapping passages\n64 tokens to read, 64 to score", 475, 90, 221, 48, 15)
    p.line("rule", 33, 138, 687, 138, RULE, .8)
    caption(p, "label", "Perplexity on the original endings", 29, 150, 355, size=15)
    # The equation is made of editable text and one fraction rule. Subscript runs
    # preserve the ordinary mathematical subscript on p without a fallback glyph.
    txt(p, "eqleft", "PPL = exp", 30, 196, 140, 54, 27, TEAL, font=SERIF)
    txt(p, "open", "(", 168, 186, 28, 65, 40, TEAL, font=SERIF)
    txt(p, "negative", "−", 184, 201, 30, 44, 25, TEAL, font=SERIF)
    txt(p, "numer", "1", 210, 181, 31, 35, 20, TEAL, font=SERIF, align="CENTER")
    p.line("fraction", 214, 216, 238, 216, TEAL, 1.1)
    txt(p, "denom", "N", 207, 215, 37, 35, 18, TEAL, font=SERIF, italic=True, align="CENTER")
    txt(p, "upper", "N", 248, 169, 40, 24, 12, TEAL, font=SERIF, italic=True, align="CENTER")
    txt(p, "sum", "∑", 247, 188, 42, 59, 34, TEAL, font=SERIF, align="CENTER")
    txt(p, "lower", "j = 1", 241, 237, 54, 25, 12, TEAL, font=SERIF, align="CENTER")
    txt(p, "log", "ln pj", 295, 198, 73, 47, 25, TEAL, font=SERIF, spans=[(4,5,{"baselineOffset":"SUBSCRIPT","italic":True})])
    txt(p, "close", ")", 360, 186, 31, 65, 40, TEAL, font=SERIF)
    p.line("definition_divider", 403, 161, 403, 265, RULE, .8)
    txt(p, "pmeaning", "pj is the probability of the actual next token, given the opening and the real tokens so far.", 422, 153, 269, 82, 16,
        spans=[(1,2,{"baselineOffset":"SUBSCRIPT","italic":True})])
    txt(p, "nmeaning", "N = 7,303 × 64 = 467,392 scored tokens.", 422, 234, 268, 55, 16)
    p.line("examplesrule", 33, 292, 687, 292, RULE, .8)
    txt(p, "illustration", "If every actual next token gets a 1-in-4 chance, perplexity is 4. Giving those tokens more probability lowers the score.", 29, 302, 660, 57, 18)
    p.footer("All five runs take the same test before training and after each cycle")
    p.notes("We set aside one thousand FineWeb-Edu documents. Seventeen were too short for a 128-token passage. The other 983 gave us 7,303 passages. We show the model the first 64 tokens and score the original ending one token at a time. We record the probability it gave the token the writer used. Then we give it that token and ask about the next one. Perplexity combines those probabilities across the whole test. If the model gave every actual next token a one-in-four chance, its perplexity would be four. A lower score means it predicted the original endings better. Every point on the next graph uses this same test.",
            "For each original test pair s, let x_s be its 64-token prompt and y_s,t its t-th real ending token. For j enumerating all (s,t), p_j = Pθ(y_s,t | x_s, y_s,1, …, y_s,t−1). N = 7,303 × 64 = 467,392. PPL = exp[−(1/N) Σ_j ln p_j]. The mean is token-weighted and the context restarts with each passage. The model receives the actual preceding tokens at test time. Prompt and special start tokens are unscored. The saved FineWeb-Edu test split contains 1,000 documents. We tokenized each independently, took consecutive non-overlapping blocks of 128 tokens and left out any shorter remainder. Seventeen documents had fewer than 128 tokens. The 983 contributing documents supply the 7,303 passages in the full test. The 256 fixed validation openings measure generated writing. A separate set of 128 validation pairs measures the effects of individual SGD updates. The learning-rate calibration used 1,024 validation pairs to compare candidate rates. These passages were held out of the ten experimental training cycles. Possible overlap with the model’s earlier pretraining is unknown. All five runs use the same tokenizer.",
            [PUBLIC[9], TEST, CONFIG, CONFIG_MIX, "data/corpus_bank/cross_corpus_v1/fineweb_edu/test/manifest.json", "data/smollm2_completion64_v2/test/manifest.json", "model_collapse/science/completion_bank_v2.py", "model_collapse/completion_data.py", "runs/20261114T001352Z-full-completion64-mixtures/calibration/selection.json"])
    return p


def loss_composition(figures, tables):
    p = title_page(12, "Where does the training loss come from?", "Real and synthetic shares of training loss", 29)
    txt(p, "sub", "Lower probability for the actual next token means more loss. Each bar is 100% of a cycle’s loss.",
        29, 57, 663, 43, 16)
    totals = {mix: [real, synthetic] for mix, real, synthetic in tables["loss_split_all_cycles"]["rows"]}
    for arm, mix, heading, chart_x in [
            ("mixed99", "99% synthetic", "99% synthetic, 1% real endings", 25),
            ("mixed50", "50% synthetic", "50% synthetic, 50% real endings", 369)]:
        key = "loss_split_" + arm
        x = chart_x + 4
        caption(p, arm + "_mix", heading, x, 98, 324, INK, 16.6)
        p.chart(arm + "_chart", figures[key], SHEET, chart_x, 124, 326, 326 * 194 / 480)
        txt(p, arm + "_axis", "Training cycle", chart_x, 253, 326, 22, 12.8, MUTED, align="CENTER")
        for i, (label, dx, width, align) in enumerate([
                ("Loss from", 0, 128, "START"), ("All 10 cycles", 128, 99, "CENTER"), ("Cycle 10", 230, 87, "CENTER")]):
            txt(p, arm + "_head_" + str(i), label, x + dx, 276, width, 20, 12.7, MUTED, bold=True, align=align)
        cycle, *last = tables[key]["rows"][-1]
        assert cycle == 10
        for i, (source, colour) in enumerate([("Real", TEAL), ("Synthetic", RUST)]):
            y = 295 + 21 * i
            p.line(arm + "_key_" + str(i), x + 4, y + 12, x + 15, y + 12, colour, 5)
            txt(p, arm + "_source_" + str(i), source, x + 16, y, 123, 25, 14.5, colour, bold=True)
            txt(p, arm + "_all_" + str(i), f"{totals[mix][i]:.1f}%", x + 128, y, 99, 25, 15.5, INK, align="CENTER")
            txt(p, arm + "_last_" + str(i), f"{last[i]:.1f}%", x + 230, y, 87, 25, 15.5, INK, align="CENTER")
    p.line("divider", 360, 105, 360, 339, RULE, .7)
    p.line("summary_rule", 33, 343, 687, 343, RULE, .7)
    txt(p, "takeaway", "In cycle 10, 100 real endings contributed almost as much loss as 9,900 synthetic endings.",
        29, 344, 663, 26, 15.8)
    p.footer("Each training step counts equally. Each run has 79 steps per cycle and 790 steps in total.")
    p.notes("Each bar is one training cycle. Green is loss on real endings, and rust is loss on endings the model wrote. On the left, only one ending in a hundred is real. Those endings account for 26 percent of the loss across training and 49 percent in the last cycle. In the equal mix, the real half contributes 90 percent across training and 93 percent in the last cycle. The model found its own endings easier to predict. What did it actually write when we gave it fresh openings?",
            "For each SGD update, the real and synthetic loss components use the same denominator, all scored ending tokens in that batch. A source’s percentage is 100 times the sum of its components divided by the sum of both components over the stated period. The cycle bars and the Cycle 10 column use 79 updates. The All 10 cycles column uses all 790 updates in that run, so cycles with larger total loss contribute more. Real and synthetic percentages add to 100% in each period. The 99% synthetic run used 100 real and 9,900 synthetic endings per cycle. The 50% run used 5,000 of each. All endings have 64 scored tokens. These shares describe the training objective. The separate intervention experiments measure the effect of a source on held-out performance. If each token across cycle 10 receives equal weight, the alternative real share for the 99% run is 47.46%. The slide follows the training-step calculation throughout.",
            [LOSS, LOSS.replace("cycle_source_summary.csv", "per_update.csv"), CONFIG, CONFIG_MIX, METRICS])
    return p


def distinct(figures):
    p = title_page(13, "How many different phrases does the model write?", "Distinct-2 and Distinct-3 across generated endings", 27)
    txt(p, "intro", "Each model finishes the same 256 validation openings. Count pairs or triples within each 64-token ending, then combine the counts across endings.", 29, 63, 661, 53, 17)
    caption(p, "toy_label", "Example ending  ·  one word per token", 29, 125, 307, MUTED, 15)
    txt(p, "toy", "go  home  go  home  go  home", 29, 151, 309, 42, 21, INK, font=SERIF)
    caption(p, "pair", "Distinct-2 counts different pairs", 29, 199, 309, BLUE, 16)
    txt(p, "pair_value", "“go home” and “home go”\n2 different pairs / 5 positions = 40%", 29, 225, 312, 49, 16)
    caption(p, "triple", "Distinct-3 counts different triples", 29, 278, 309, PURPLE, 16)
    txt(p, "triple_value", "“go home go” and “home go home”\n2 different triples / 4 positions = 50%", 29, 304, 315, 55, 16)
    p.line("divider", 351, 126, 351, 352, RULE, .8)
    caption(p, "metric", "Different groups / all positions (%)", 363, 119, 329, INK, 15)
    p.chart("chart", figures["distinct"], SHEET, 363, 147, 324, 174.63)
    p.legend("pairs", 370, 319, "Distinct-2", BLUE, 144)
    p.legend("triples", 518, 319, "Distinct-3", PURPLE, 152)
    txt(p, "axis", "Model-written share of training endings", 363, 341, 326, 24, 13, MUTED, align="CENTER")
    p.footer("Cycle 10, pooled over 256 endings  ·  At 99% and 100% synthetic, about 27% of pairs and 36% of triples are distinct")
    p.notes("What do the models write when we let them choose every token? We give each version the same 256 openings from a separate validation set and let it write its endings by greedy decoding. Imagine this six-token ending: go home go home go home. Read two tokens and slide across by one. There are five pair positions, and only two different pairs, go home and home go. Distinct-2 is two fifths. For triples there are two different types in four positions, giving one half. For the measured bars, we pool the counts across all 256 endings and form groups inside each ending. At 99 and 100 percent synthetic, about 27 percent of pairs and 36 percent of triples are distinct. Could a collection look varied even when individual endings narrow?",
            "The six illustrated words stand for six tokens and form one invented ending. At each measured checkpoint, the generator produces 256 greedy 64-token endings from fixed validation prompts. The cycle-ten Distinct-n score is the number of different n-token sequences across all outputs divided by the total number of n-token positions. Sequences stay inside a single ending. Actual denominators are 256 × 63 = 16,128 pairs and 256 × 62 = 15,872 triples. The common pretrained values are 39.2% and 55.4%. At cycle ten, 99%/100% synthetic give 27.3%/27.6% pairs and 35.7%/35.7% triples to one decimal place. A repeated group counts once among the different types and once per occurrence in the denominator.",
            [OUTPUT, "model_collapse/science/metrics.py", CONFIG, CONFIG_MIX, METRICS])
    return p


def entropy(figures):
    p = title_page(14, "Can a collection of repetitive endings look varied?", "Pooled and within-ending token entropy over ten training cycles", 27)
    txt(p, "definition", "Entropy rises with a wider, more even mix of tokens. Take two endings, “go go” and “home home”.",
        29, 55, 662, 29, 15.6)
    panels = [
        ("pooled", 29, 25, "Pooled across all endings",
         "Combine the token counts from all 256 endings.\n“go” and “home” are equally common (0.69 nats)."),
        ("within", 373, 369, "Within an ending",
         "Score each 64-token ending. Average the 256 scores.\nEach example ending uses one token type (0 nats)."),
    ]
    for key, x, chart_x, heading, explanation in panels:
        caption(p, key + "_heading", heading, x, 82, 324, INK, 17)
        txt(p, key + "_definition", explanation, x, 105, 325, 42, 14.2)
        txt(p, key + "_units", "Change from cycle 0 (nats)", x, 140.5, 320, 21, 12.4, MUTED)
        p.chart(key + "_chart", figures["entropy_" + key], SHEET, chart_x, 164, 326, 326 * 206 / 480)
        txt(p, key + "_cycle", "Training cycle", chart_x, 301, 326, 23, 13, MUTED, align="CENTER")
    p.line("divider", 360, 88, 360, 300, RULE, .7)
    caption(p, "mixture", "Synthetic share", 29, 322, 122, MUTED, 13)
    for index, (label, colour) in enumerate([("0%", TEAL), ("50%", BLUE), ("80%", OCHRE), ("99%", PURPLE), ("100%", RUST)]):
        p.legend("share_" + str(index), 151 + index * 109, 322, label, colour, 96, "DASH" if label == "100%" else "SOLID")
    txt(p, "answer", "At 50% synthetic, pooled entropy rose 0.16 nats by cycle 10. Within-ending entropy fell 0.13 nats.",
        29, 343, 664, 27, 15.1, spans=[(0, 16, {"bold": True, "foregroundColor": paint(BLUE)})])
    p.footer("Each point uses the same 256 validation openings. Cycle 0 is the pretrained model.")
    p.notes("Imagine one ending says go twice and another says home twice. Across the two endings, go and home are equally common. Inside either ending, only one token appears. That is the distinction these plots measure. On the left we count the tokens from all 256 endings together. On the right we measure each ending first and average its score. Follow the blue line in each plot. Each dot is a training checkpoint, and zero is where the model started. By cycle ten, pooled entropy has risen by 0.16 nats, while entropy inside an ending has fallen by 0.13 on average. Do individual endings also repeat longer phrases?",
            "For each checkpoint, the model greedily generates a 64-token ending for each of the same 256 held-out validation openings. Both measures use empirical Shannon entropy H = −Σ p ln p, where p is the observed frequency of a token divided by the number of tokens counted. Pooling uses all 16,384 emitted tokens. The within-ending score is the arithmetic mean of the 256 entropies calculated from 64 tokens each. Treat each word in the toy example as one token. Its pooled score is ln(2) = 0.693 nats and each ending scores zero. Both plots show change from the shared pretrained checkpoint. The absolute starting scores are 5.8922 nats pooled and 3.0568 nats within. A negative point means the score fell from its own starting value. At 50% synthetic, the final scores are 6.0523 and 2.9281 nats. Token entropy measures frequency diversity. The next slide measures phrase repetition directly.",
            [OUTPUT, "model_collapse/science/metrics.py", CONFIG, CONFIG_MIX, METRICS])
    return p


def repetition_close(figures):
    p = title_page(15, "How often does a four-token phrase repeat?", "Counting repeats within an ending and the 50/50 conclusion", 28)
    txt(p, "definition", "Move forward one token at a time. Count a four-token group as a repeat if it has already appeared in that same ending.", 29, 62, 663, 50, 17)
    caption(p, "toy_label", "Six tokens give three four-token groups", 29, 116, 315, MUTED, 15)
    txt(p, "toy", "go  home  go  home  go  home", 29, 142, 311, 40, 20, INK, font=SERIF)
    for key, group, status, y, colour in [
            ("a", "go home go home", "first time", 184, MUTED),
            ("b", "home go home go", "first time", 211, MUTED),
            ("c", "go home go home", "repeat", 238, RUST)]:
        txt(p, key+"_group", group, 29, y, 190, 28, 16, INK)
        txt(p, key+"_status", status, 219, y, 117, 28, 15, colour, bold=status=="repeat")
    txt(p, "toy_rate", "1 repeated group out of 3", 29, 271, 310, 31, 17, RUST, bold=True)
    p.line("divider", 351, 118, 351, 286, RULE, .8)
    caption(p, "metric", "Repeated groups (%) by training cycle", 363, 107, 327, INK, 15)
    p.chart("chart", figures["repetition"], SHEET, 366, 134, 316, 170.32)
    p.legend("real", 503, 294, "0%", TEAL, 62)
    p.legend("equal", 562, 294, "50%", BLUE, 66)
    p.legend("almost", 628, 294, "99%", PURPLE, 66)
    txt(p, "axis", "Model-written share", 363, 294, 138, 23, 13, MUTED, bold=True)
    band = p._id("result_band")
    box = element_position(p.id, 0, 322, 720, 83)
    p.requests.extend([{"createShape": {"objectId": band, "shapeType": "RECTANGLE", "elementProperties": box}},
                       {"updateShapeProperties": {"objectId": band, "shapeProperties": {"shapeBackgroundFill": solid(NIGHT), "outline": {"propertyState": "NOT_RENDERED"}}, "fields": "shapeBackgroundFill,outline"}}])
    p.items.append({"type": "shape", "id": band, "box_pt": [0,322,720,83]})
    txt(p, "finding", "At 50/50, test perplexity went from 17.96 to 18.59. Repeated groups rose from 33.2% to 46.3%, about 20 to 28 of 61 per ending.", 29, 328, 664, 51, 18, WHITE)
    txt(p, "foot", "One model, one seed, ten cycles  ·  Same 256 openings and greedy decoding at every checkpoint", 29, 378, 629, 20, 11, MINT)
    txt(p, "page", "15", 654, 378, 37, 20, 11, MINT, align="END")
    p.notes("Read the six tokens on the left in groups of four, moving one place at a time. Only the third group repeats the first, so one of three counts. A 64-token ending has 61 such positions. In the equal mixture, repeats rose from about 20 to 28 per ending, while test perplexity went from 17.96 to 18.59. Prediction on real text changed relatively little even as the model’s own writing became more repetitive. So far, every synthetic ending has replaced a real one. What if we kept all the originals?",
            "The repeated-four-gram rate for one ending is (61 minus the number of different four-token sequences in that ending) divided by 61. We average over 256 fixed validation openings. First occurrences are excluded and overlapping windows count. The denominator is windows, separate from the fraction of endings containing any repeat. The chart shows the 0%, 50% and 99% synthetic runs, tagged by their generated share of training endings. At cycle ten the rates are 31.2%, 46.3% and 58.8%. Multiplying the 50/50 rates by 61 gives the average repeated-window counts, about 20.3 at the common starting checkpoint and 28.3 at cycle ten. The complete held-out test and generated-output probe use different passages. One model, one seed and ten cycles do not establish a universal mixture threshold or permanent stability.",
            [OUTPUT, TEST, "model_collapse/science/metrics.py", METRICS, CONFIG_MIX, previous.REPORT])
    return p


def future_work():
    p = Page(16, "Which synthetic endings are worth adding?", TIMES[15],
             "Next term’s experiments on adding, generating, scoring and selecting endings", dark=True)
    caption(p, "kicker", "Next term", 29, 17, 660, MINT, 14)
    txt(p, "title", p.title, 28, 42, 665, 50, 30, WHITE, font=SERIF)
    questions = [
        ("Does adding 20 synthetic endings to 100 real ones improve prediction on unseen text?", "20 synthetic endings to 100 real ones"),
        ("Which helps more, rewriting a real ending in new words or generating one from the opening alone?", "rewriting a real ending"),
        ("Can a fixed score based on sentence length and repeated phrases predict which endings help training?", "sentence length and repeated phrases"),
        ("Which 20 should we keep? Compare random picks, top scores and a set that also covers rare phrases.", "Which 20 should we keep?"),
    ]
    body = "\n".join(question for question, _ in questions)
    oid = txt(p, "questions", body, 27, 100, 662, 263, 19, WHITE, spacing=102)
    p.requests.append({"createParagraphBullets": {"objectId": oid, "textRange": {"type": "ALL"},
                                                  "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE"}})
    # Google Slides applies the paragraph's colour to its bullet once the list exists.
    p.requests.append({"updateTextStyle": {"objectId": oid, "textRange": {"type": "ALL"},
                                          "style": {"foregroundColor": paint(WHITE)}, "fields": "foregroundColor"}})
    layout = {"indentStart": pt(24), "indentFirstLine": pt(6), "spaceBelow": pt(16), "spacingMode": "NEVER_COLLAPSE"}
    p.requests.append({"updateParagraphStyle": {"objectId": oid, "textRange": {"type": "ALL"},
                                               "style": layout, "fields": ",".join(layout)}})
    for _, phrase in questions:
        start = body.index(phrase)
        p.requests.append({"updateTextStyle": {
            "objectId": oid, "textRange": {"type": "FIXED_RANGE", "startIndex": start, "endIndex": start + len(phrase)},
            "style": {"bold": True, "foregroundColor": paint(MINT)}, "fields": "bold,foregroundColor",
        }})
    p.items[-1]["native_bullets"] = len(questions)
    p.footer("Measure perplexity on unseen real passages. Check rare words separately.")
    p.notes(
        "I’d keep all hundred real endings and add twenty synthetic ones. Would a rewrite of a real ending teach the model more than a fresh continuation? I’d test whether sentence length and repetition tell us which examples help. Then I’d compare picking the highest scores with saving some places for rare phrases, like the ferry example from the start.",
        "Add examples. Keep all 10,000 original FineWeb-Edu training pairs per cycle and add 2,000 model-written alternatives. "
        "That is 20 extra per 100 originals, or one sixth of the combined set. Compare with training once on the originals and with "
        "training on the originals plus 2,000 repeated original pairs from the same openings. The second control matches student updates "
        "and target-token exposure. Track generation cost separately. Use the same initial SmolLM2-135M and SGD settings, and repeat across matched seeds.\n\n"
        "Generate endings. Give the same frozen generator the same training openings and decoding settings. In one condition it sees just the opening. "
        "In the other it also sees the real ending and is asked to restate its facts. The student always sees the original 64-token opening and trains on 64 ending tokens. "
        "Audit a sample for factual changes and for whether the rewrite follows naturally from the opening. WRAP and the FinePhrase study motivate this comparison.\n\n"
        "Score endings. Every ending has 64 tokens. Use a fixed sentence splitter and ignore sentence fragments at the two edges. A first rule could award one point "
        "if mean words per complete sentence falls in the middle 80% of original training endings, and one if the fraction of repeated four-token phrases "
        "is at or below their 90th percentile. Flag endings with no complete sentence and award no length point. Break ties with a fixed seed. Freeze the rule on a development split. "
        "Train matched short runs on equal-size batches from each score band. Check how much each batch reduces loss on separate real validation text. "
        "FineWeb tested deterministic text filters on web data. Their usefulness for these generated endings is an empirical question.\n\n"
        "Select a set. From a common candidate pool, compare random selection, the highest individual scores, and selection by score with places reserved "
        "for rare phrases found in original training text. Match the number of selected endings and student updates. Define rarity using only original training counts. "
        "Agree the rules on validation data before testing. Compare overall perplexity on the same 7,303 held-out real passages, loss on their rare tokens, "
        "and repeated phrases in endings from the 256 fixed writing prompts. QuRating motivates the score comparison. Jiao and Xiong motivate testing the composition of the selected set.",
        ["docs/project/Project_Proposal.docx (research questions, evaluation and mitigation)", previous.REPORT, CONFIG_MIX, TEST, OUTPUT,
         *[f"{name} — {url}" for name, url in NEXT_TERM_PAPERS.items()]],
    )
    return p


def revise_text(p, key, value):
    oid = p.id + "_" + key
    entry, = [v for v in p.items if v["id"] == oid]
    entry["text"] = value
    edits = [v["insertText"] for v in p.requests if v.get("insertText", {}).get("objectId") == oid]
    assert len(edits) == 1
    edits[0]["text"] = value
    if key == "title":
        p.title = value


def author(figures, tables=None):
    old = previous.author(figures)
    pages = [old[0], motivation(), collapse(), design(), training(), scoring(),
             *old[3:8], loss_composition(figures, make_tables() if tables is None else tables),
             distinct(figures), entropy(figures), repetition_close(figures), future_work()]
    for i, p in enumerate(pages, 1):
        p.index, p.seconds = i, TIMES[i-1]
        if i > 1:
            revise_text(p, "page", str(i))
    first, full, one, eighty, equal = pages[6:11]
    revise_text(first, "title", "With original endings, perplexity stays near 18")
    revise_text(first, "sub", "Cycle 0 is the shared start (17.96). With original endings, cycle 10 scores 17.73.")
    revise_text(one, "title", "Even 1% original endings changes the result")
    revise_text(full, "sub", "Every opening still comes from FineWeb-Edu. The model now writes every ending.")
    revise_text(full, "title", "At 100% synthetic, perplexity reaches 1,409")
    revise_text(one, "sub", "At 99% synthetic, final perplexity is 164.41. With every ending generated, it is 1,409.")
    revise_text(equal, "sub", "At cycle ten, perplexity is 18.59 for the equal mix and 17.73 for original endings only.")
    for build in pages[6:11]:
        revise_text(build, "plotheading0", "Test perplexity   ·   full range")
        revise_text(build, "plotheading1", "Same scores   ·   zoom from 16 to 26")
        revise_text(build, "foot", "Each point scores the same held-out passages  ·  For values above 26, follow the left plot  ·  Lower perplexity is better")
    first.narration = "The green line keeps every original ending. Cycle zero is the pretrained model. Both plots show the same results: the left fits the largest score we will see, and the right magnifies the band from 16 to 26. The vertical axis measures perplexity and lower is better. With original endings the score starts at 17.96 and finishes at 17.73."
    full.narration = "Now the model writes every ending. The openings stay exactly the same. The rust line reaches 1,409 after ten cycles. The model assigns much less probability to what the original authors wrote. What difference would one original ending in each hundred make?"
    one.narration = "The purple line answers that question. With one original ending in a hundred, final perplexity comes down from 1,409 in the fully synthetic case to 164. It still ends more than nine times above the starting score. A small amount of original writing made a large difference here."
    eighty.narration = "At eighty percent synthetic, look at the enlarged plot on the right. The ochre line reaches 24.17 in cycle two, then comes back down. It ends at 19.71, a little above the all-original run."
    equal.narration = "Now add the fifty-fifty mix in blue. Its final value is 18.59, close to the starting 17.96. The enlarged plot shows the remaining gap to training on original endings. Why is the equal mix so different from the 99 percent run? Let’s look at the endings each model found hard to predict."
    return pages
