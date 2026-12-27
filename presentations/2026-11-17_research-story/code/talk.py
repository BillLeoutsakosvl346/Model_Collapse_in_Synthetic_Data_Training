"""Nine timed pages and eight skipped discussion pages. No Google API calls."""
from native import (Page, INK, NIGHT, PAPER, MUTED, RULE, TEAL, RUST, OCHRE, PURPLE, BLUE,
                    MINT, PEACH, WHITE, SANS, SERIF)

WEEKLY="https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit"
METRICS="https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit"
NATURE="Shumailov et al., Nature 631, 755–759 (2024). https://doi.org/10.1038/s41586-024-07566-y"
REUSE="reports/20261108T173505Z-full-completion64/analysis/four-condition"
DEC="reports/20261110T234038Z-full-completion64-decoding/generated/decoding-20261111"
FRACTIONS="reports/20261111_fineweb_fraction_audit"
SMOL="reports/20261111T210854Z-full-completion64-mixtures"
SGD="reports/20261114T001352Z-full-completion64-mixtures"
SGD_MORE="reports/20261114T150912Z-full-completion64-mixtures"
FORK="reports/20261116T195118Z-epoch-ablation/generated/verified-20261116"
ADAM="reports/20261113T183849Z-gradient-diagnostic"
WIKI="reports/20261030T180755Z-full-paired-final5"
WIKIREAL="reports/20261102T154833Z-full-continued"
REAL20="reports/20261110T151528Z-full-completion64/analysis/constant-real20"
OPT,SMOLNAME="OPT-125M","SmolLM2-135M"


def pages(d, figs, sheet):
    out=[]
    def page(title, seconds, role, dark=False):
        p=Page(len(out)+1,title,seconds,role,backup=len(out)>=9,dark=dark)
        out.append(p)
        return p

    p=page("When models write their training data",33,"Open with an actual continuation and the research question.",True)
    p.text("project","CAMBRIDGE ENGINEERING  /  PART IIB",33,28,385,26,13,MINT,bold=True)
    p.text("title","When models write\ntheir training data",28,84,447,143,45,WHITE,SERIF,spacing=103)
    p.text("question","Can it still predict real text?",32,250,398,65,23,MINT)
    p.line("divide",457,82,457,310,"#658D82",1)
    p.text("quotehead","A MODEL CONTINUATION",478,87,212,22,12,MINT,bold=True)
    excerpt="Fish and Wildlife Service (FWS) Fish and Wildlife Service (FWS)"
    assert excerpt in d.examples["conditions"]["sampling"]["outputs"][0]["generated_continuation"]
    p.text("quotation","“"+excerpt+"…”",475,122,212,143,21,WHITE,SERIF,italic=True,spacing=104)
    p.text("quotecap","First fixed probe prompt\nOPT, cycle 10, five-beam output",478,267,217,52,13,MINT)
    p.line("base",35,347,685,347,"#658D82",.8)
    p.text("byline","Bill Leoutsakos",32,354,190,33,17,WHITE,bold=True)
    p.text("date","17 November 2026",457,355,231,30,15,MINT,align="END")
    p.notes(
        """On the right is a language model finishing a real passage about a regulatory meeting. It gets stuck repeating an agency name. We used the first prompt in a fixed set, so anyone can find the same passage. It is an illustration. The model behind it actually performed quite well on our aggregate prediction test. That puzzle motivates my question. If a model writes the text its successor learns from, which choices help it keep predicting real text?""",
        """The quote is a contiguous excerpt with a marked truncation from validation probe 0. M10 was trained on pure-sampled targets and displayed with the common five-beam probe decoder. The example backup shows two conditions on this prompt. The full prompt and four conditions are preserved in data/sample_excerpts.json. The empirical question concerns small language models under controlled recursive fine-tuning.""",
        [DEC+"/examples.json","data/sample_excerpts.json",WEEKLY,NATURE])

    p=page("Learning from the next 64 tokens",63,"Establish what gets generated, what is trained, and what the real test measures.")
    p.header(size=32)
    p.text("sub","One training example from FineWeb-Edu",29,70,658,36,20,MUTED)
    p.line("midrule",32,115,687,115,RULE,.9)
    p.text("promptlab","SOURCE DOCUMENT",29,133,175,23,12,MUTED,bold=True)
    p.text("prompt","64 real tokens",28,161,176,45,23,INK,SERIF)
    p.text("promptdesc","Matched across\ntarget sources.",29,215,166,58,17,INK)
    p.line("promptroute",192,185,230,185,INK,1.5,True)
    p.text("targetlab","NEXT 64 TOKENS",240,133,219,23,12,MUTED,bold=True)
    p.text("real","Original continuation",239,158,232,42,20,TEAL,bold=True)
    p.text("or","or",240,195,43,25,14,MUTED)
    p.text("synthetic","Previous model’s\ncontinuation",239,219,221,63,20,RUST,bold=True)
    p.line("updateroute",463,185,493,185,INK,1.5,True)
    p.text("studentlab","CONTINUED TRAINING",506,133,185,23,12,MUTED,bold=True)
    p.text("student","Next model",505,161,180,43,23,INK,SERIF)
    p.text("studentdesc","One epoch on 10,000 pairs. This model writes the next cycle’s synthetic targets.",506,211,183,84,16,INK)
    p.line("evalrule",32,302,687,302,RULE,.9)
    equation="PPL = exp(Ltest)"
    p.text("metric",equation,28,312,220,44,24,TEAL,SERIF,
           spans=[(11,15,{"baselineOffset":"SUBSCRIPT"})])
    p.text("meaning","Higher perplexity means the model assigned less probability\nto the real continuation tokens, on average.",258,311,432,51,15.5,INK)
    p.footer("Model collapse describes a loss of fidelity to the original data distribution across recursive generations.")
    p.notes(
        """Synthetic targets let us make a continuation for a prompt without acquiring a new human answer. In a recursive experiment, the current model writes some or all of the answers that will train the next one. Over generations, this feedback can make the model lose features of the original text distribution. That is what we mean by model collapse. Here every example starts with 64 real tokens. The following 64 tokens either come from the document or from the previous checkpoint on that exact prompt. We train only on those continuation positions. In the main fresh-data experiments, each cycle brings ten thousand new prompts and one epoch of training. We then ask the model to predict the original continuations of a fixed, separate real test set. We take the exponential of its mean token loss. Higher perplexity means the real tokens became more surprising.""",
        """The input is BOS, 64 prompt tokens and 64 continuation tokens. Attention spans the full input. The loss mask selects positions 65–128 inclusive. Fixed evaluation uses 7,151 OPT pairs or 7,303 SmolLM2 pairs with 64 scored targets per pair. Across models the documents are matched by assignment but the token windows differ. Each mixture keeps selected continuations at their original rows and uses its own preceding checkpoint. The repeated-prompt controls explicitly reuse cycle one's chunk. The earlier full-text pilot had a different context and scoring contract.""",
        ["docs/methodology.md","docs/metrics.md","model_collapse/completion_mixing.py",WEEKLY,METRICS])

    p=page("Generated targets worsened real-text prediction",75,"Separate recursive deterioration from ordinary data reuse.")
    p.header(size=29)
    p.text("sub","OPT test perplexity after ten cycles. All four runs started at 29.18.",29,74,664,37,18,MUTED)
    e=lambda a,c=10,k="test_perplexity":d.early_value("matched_fineweb",a,c,k)
    ctl=[["Prompt policy","Real targets","Five-beam targets"],
         ["Fresh each cycle",f"{e('fresh_real'):.2f}",f"{e('fresh_synthetic'):.2f}"],
         ["Same prompts",f"{e('repeated_real'):.2f}",f"{e('repeated_synthetic'):.2f}"]]
    sizes={(r,c):22 for r in [1,2] for c in [1,2]}
    p.table("control",ctl,33,137,[153,108,134],[39,48,48],sizes,
            {(r,c):(TEAL if c==1 else RUST) for r in [0,1,2] for c in [1,2]})
    p.line("asiderule",454,135,454,294,RULE,.9)
    p.text("asidetitle","Where overfitting shows up",471,135,218,60,21,INK,SERIF)
    p.text("aside","Reusing real text drove training loss down. Test perplexity reached 28.35 at cycle 2, then rose to 28.61.",471,203,215,115,17,INK)
    p.text("take","The largest loss of predictive ability occurred with fresh prompts.",30,318,653,37,20,RUST,bold=True)
    p.footer("OPT-125M, AdamW with cosine decay. Complete test of 7,151 real continuation pairs.")
    p.notes(
        """The first alternative explanation is ordinary overfitting. Our early WikiText experiment showed why that matters. Repeatedly training on real text alone raised test perplexity from about 34 to 85. Here we can disentangle two factors. Read across the first row. With fresh prompts, keeping the original continuations gave a final score of 28. For synthetic targets, beam search keeps five candidate sequences at each step and returns its highest-scoring continuation. Training on those continuations gave 342. Now read down the real column. On the repeated data, training loss kept falling while the real test worsened slightly after cycle two. That is a recognizable overfitting signature. Repeating the synthetic prompts actually reduced the final damage compared with fresh prompts. Prompt reuse alone cannot account for the large recursive effect here.""",
        """All four OPT trajectories share the initial checkpoint, continuation-only objective, number of updates and teacher-forced full-test scope. Fresh and repeated controls match tensor-for-tensor after epoch one within each target source. Repeated synthetic means regenerating targets from the preceding model on the same prompts. It does not mean freezing one synthetic corpus for ten cycles. On repeated real data the fixed training NLL falls from 3.29332 at cycle 2 to 3.14322 at cycle 10. The fixed test remains better than the original M0 in that arm. WikiText used a different repeated-block protocol. A rise in test perplexity alone has multiple possible causes.""",
        [REUSE+"/metrics.csv","data/early_controls.csv",WIKIREAL+"/report.md",WEEKLY])

    p=page("Sampling made self-training less damaging",72,"Intervene on target construction at a fixed 100% synthetic fraction.")
    p.header(size=30)
    p.text("sub","Same OPT model, same fresh prompts, every training target generated.",29,72,661,35,18,MUTED)
    p.legend("lg",39,113,"Greedy",RUST,107)
    p.legend("ls",153,113,"Pure sampling",OCHRE,150)
    p.chart("decoder",figs["decoder"],sheet,26,142,391,215)
    p.line("divide",433,119,433,347,RULE,.9)
    p.text("cap","REPEATED FOUR-TOKEN PHRASES",450,121,243,22,12,MUTED,bold=True)
    p.text("scope","In the actual cycle-10 training text",450,147,235,45,17,INK)
    p.text("greedy",f"{100*d.mix(OPT,'greedy',10,'d10_mean_within_repeated_4gram_rate'):.1f}%",448,191,122,57,35,RUST,SERIF)
    p.text("sampling",f"{100*d.mix(OPT,'sampling',10,'d10_mean_within_repeated_4gram_rate'):.1f}%",572,191,115,57,35,OCHRE,SERIF)
    p.text("gl","Greedy",450,246,112,27,15,RUST,bold=True)
    p.text("sl","Sampling",574,246,116,27,15,OCHRE,bold=True)
    p.text("endpoints","Final test perplexity\n390.99 greedy  /  31.88 sampled",450,290,243,64,16,INK)
    p.footer("Each arm started at 29.18. Even with sampling, test perplexity rose in all ten cycles.")
    p.notes(
        """The second experiment changes only how OPT writes its targets. Greedy decoding always takes the highest-probability token. Pure sampling draws from the model’s predicted distribution at each position. Both runs use the same hardware, prompts and training settings. The plot follows all ten cycles. Greedy training finishes at 391 perplexity. Sampling finishes at 32, about nine percent above the start. On the right we can look at the material the models actually learned from in the final cycle. About 53 percent of four-token windows repeat inside a greedy continuation, against three percent for sampling. Recall our opening quote. It came from the sampling-trained model when we asked it to use five beams for display. How we generate training text and how we display a checkpoint are separate choices.""",
        """These two arms both used RTX PRO 4500, persistent AdamW and a global cosine schedule. Pure sampling used temperature 1 with no top-k or top-p truncation. At fixed output length the repetition rate counts surplus occurrences of four-grams within each continuation divided by its 61 windows, then averages across 10,000 D10 training rows written by M9. Test likelihood is teacher-forced on real targets after M10 training. Under the common five-beam M10 output probe, greedy-trained and sampling-trained repetition is 52.23% and 39.61%, respectively. The historical five-beam training arm ended at 342.01 on RTX PRO 4000. The repetition contrast characterizes the training labels; its causal mediation was not separately tested.""",
        [DEC+"/metrics.csv",DEC+"/training_target_statistics.json","data/sample_excerpts.json",WEEKLY])

    p=page("Real targets reduced drift in both models",76,"Compare seven measured mixtures within each tokenizer.")
    p.header(size=31)
    p.text("sub","Five-beam training targets, AdamW, ten cycles",29,72,658,33,18,MUTED)
    p.text("lefttitle","At 99% synthetic",29,132,195,43,23,INK,SERIF)
    p.text("opt",f"{d.mix(OPT,'mixed99',10,'test_ppl_ratio'):.2f}×",27,187,188,49,34,BLUE,SERIF)
    p.text("optlabel","OPT-125M baseline",30,235,177,31,15,BLUE,bold=True)
    p.text("smol",f"{d.mix(SMOLNAME,'mixed99',10,'test_ppl_ratio'):.2f}×",27,273,188,49,34,PURPLE,SERIF)
    p.text("smollabel","SmolLM2-135M baseline",30,321,187,30,15,PURPLE,bold=True)
    p.line("divide",218,119,218,350,RULE,.9)
    p.legend("lopt",242,111,"OPT-125M",BLUE,154)
    p.legend("lsmol",402,111,"SmolLM2-135M",PURPLE,184)
    p.chart("fractions",figs["fraction"],sheet,240,138,417,226)
    p.footer("Bars show cycle-10 perplexity divided by each model’s own starting value. Each group is a tested mixture.")
    p.notes(
        """We can also change how often we keep the real continuation. Here the synthetic rows use five-beam generation. The horizontal groups are seven tested percentages, spaced as categories so you can read the three nearest to one hundred. The vertical scale is final test perplexity divided by each model’s own starting value. One means unchanged. Both models rank the fractions in the same order. Compare the 99 percent group with the 100 percent group. With entirely synthetic targets, OPT ends near twelve times its starting perplexity and SmolLM2 near seventeen times. Keeping just one real continuation in a hundred brings those ratios down to 2.83 and 3.25. That is a large reduction, and substantial deterioration remains. What can give so few real rows that much leverage?""",
        """The shared fractions are 0, 50, 80, 95, 99, 99.9 and 100 percent. OPT also has measured 20, 85 and 90 percent settings. The complete OPT experiment includes more than the seven settings shown in the cross-model comparison. Within-model normalization avoids comparing absolute PPL across tokenizers. OPT starts at 29.176318 on 7,151 pairs. SmolLM2 AdamW starts at 17.967920 on 7,303 native pairs. OPT's highest-fraction arms span two GPU classes; the full SmolLM2 sweep used one hardware class. The sample is one seed per condition, and the global cosine step size fell from 5e-6 to 1e-6. Ordered endpoints do not establish an unmeasured threshold or long-run stability.""",
        [FRACTIONS,SMOL+"/report.md","data/mixtures_decoders.csv",WEEKLY])

    p=page("Real targets supplied nearly half the mean batch loss",63,"Move from the two-model result to a directly measurable SGD mechanism.")
    p.header(size=27)
    p.text("sub","SmolLM2, greedy targets, constant-rate SGD. One percent of the rows were real.",29,72,663,34,17.5,MUTED)
    p.text("big",f"{100*d.step('mixed99',10,'real_share_of_mean_batch_loss'):.1f}%",26,134,252,99,58,TEAL,SERIF)
    p.text("biglabel","Real share of mean\nbatch loss at cycle 10",29,236,245,68,22,INK,bold=True)
    p.text("weight",f"{100*d.step('mixed99',10,'real_share_of_corpus_token_loss'):.1f}% when all tokens are pooled.",29,312,243,50,15.5,MUTED)
    p.legend("lloss",287,122,"Real loss share",TEAL,165)
    p.legend("lrows",480,122,"Real row share",MUTED,166,dash="DASH")
    p.chart("loss",figs["loss"],sheet,278,158,405,207.4)
    p.footer("The primary percentage gives each of the 79 optimiser steps in a cycle equal weight.")
    p.notes(
        """To investigate that question we switched to a setting where we could measure the contribution of each training source during the actual update. This is SmolLM2 with greedy targets and plain stochastic gradient descent, or SGD, at a constant rate. Consider the 99 percent synthetic run. Each epoch has a hundred real rows and ninety-nine hundred generated ones. The real row share stays at one percent. Their share of the training loss starts at 6.5 percent and reaches 49.1 percent. By the final cycle a real target costs 5.33 nats per token, whereas the model’s own targets cost about 0.06. The real answers remain surprising. Loss measures that surprise. To find out whether it helps prediction, we have to intervene on the update.""",
        """Cycle share = mean over updates of the real loss term divided by the sum of the mean real and synthetic terms. It is a ratio of means, neither the mean of the update shares nor a gradient norm. Equal weight per update gives 49.0877%. Pooling all scored tokens gives 47.4622%; each full batch has 128 rows and the final batch 16. A denominator is 64 tokens per row. In this recipe complete-test PPL starts at 17.95798 and ends at 17.73 with all real, 164.41 with 99% synthetic and 1,408.61 with all synthetic. This FP32, no-momentum, no-weight-decay, unclipped SGD run at LR 0.01 also changes decoder, precision and schedule relative to historical AdamW. It is a different experiment.""",
        [SGD+"/report.md",SGD+"/generated/loss-shares-20261114/cycle_loss_shares.csv","data/sgd_diagnostics.csv","docs/metrics.md"])

    p=page("Including real targets improved the next step",62,"Test held-out effects directly at the same model weights.")
    p.header(size=29)
    p.text("sub","Compare updates from the same weights on 128 held-out real pairs.",29,73,662,48,17.5,MUTED)
    p.line("line1",32,140,688,140,RULE,.9)
    p.text("realcount","563 / 563",28,155,253,69,40,TEAL,SERIF)
    p.text("realcase","Including real targets lowered probe loss",271,151,418,42,20,TEAL,bold=True)
    p.text("realcomp","Both sources compared with synthetic alone.\nDenominator counts updates containing a real row.",272,199,413,49,15.5,INK)
    p.line("line2",32,250,688,250,RULE,.9)
    p.text("syntcount","778 / 790",28,265,253,69,40,RUST,SERIF)
    p.text("syntcase","Including synthetic targets raised probe loss",271,261,418,45,19.5,RUST,bold=True)
    p.text("syntcomp","Both sources compared with real alone.\nDenominator counts every update in the run.",272,309,414,48,15.5,INK)
    p.footer("Conditional one-step comparisons across ten cycles of the 99% synthetic run.")
    p.notes(
        """At each observed set of weights we make temporary versions of the next SGD step. One uses both components, one keeps only the real component and one keeps only the synthetic component. We retain the original denominator, so an individual real row has the same coefficient in each comparison. For the top number, compare the mixed step with the synthetic-only step. Adding the real part lowered loss on the fixed real probe in every one of the 563 updates that actually contained a real row. For the lower number, compare the mixed step with the real-only step. Adding the synthetic part raised probe loss in 778 of 790 updates. These counts tell us about single decisions at the weights training actually reached.""",
        """Each source gradient is the sum of its token gradients divided by all scored tokens in the effective batch. The vectors add before their norms are taken. Probe NLL is a nonlinear function of the changed weights. Thus the two conditional effects need not add to the total change from leaving the weights untouched. Numerical resolution is 1e-6 NLL. The other 227 updates contain no real rows and are excluded from the real-inclusion denominator. Reusing one probe and training trajectory makes these counts descriptive, with no independent-training-replicate confidence claim. The probe is separate from the 7,303-pair complete test.""",
        [SGD+"/report.md","data/sgd_diagnostics.csv","docs/metrics.md",WEEKLY])

    p=page("Removing real targets changed the whole epoch",84,"Test the correction on independently evolving one-epoch branches.")
    p.header(size=28.5)
    p.text("sub","Three copies of the same cycle-9 model, the same saved targets and the same batch order.",29,73,664,40,17,MUTED)
    p.legend("lreal",37,119,"Real only",TEAL,111)
    p.legend("lboth",158,119,"Both",PURPLE,83)
    p.legend("lsyn",249,119,"Synthetic only",RUST,155)
    p.chart("fork",figs["fork"],sheet,23,150,394,214)
    p.line("divide",431,122,431,350,RULE,.9)
    p.text("forkhead","END OF CYCLE 10",449,123,240,23,12,MUTED,bold=True)
    for row,(key,label,color) in enumerate([("synthetic","Synthetic only",RUST),("both","Both sources",PURPLE),("real","Real only",TEAL)]):
        y=154+row*39
        p.text(key+"label",label,450,y+4,136,31,16,color,bold=True)
        p.text(key+"value",f"{d.end(10,key,'probe_ppl_end'):.1f}",586,y-2,100,40,23,color,SERIF,align="END")
    p.text("tail","One of the final 16 rows was real. On that step, mixed-model probe perplexity fell from 216.6 to 170.5.",450,281,235,77,15.5,INK)
    p.footer("Fixed 128-pair validation probe. Each branch retained the original batch denominator.")
    p.notes(
        """A temporary step does not show what happens once different updates have carried the model to different weights. So we restored three identical copies of the checkpoint entering cycle ten. We froze the same ten thousand training rows and kept the batch order. One copy used both sources, one omitted the real terms, and one omitted the synthetic terms. Crucially, we kept the original scale of every retained row. Each copy then recomputed its own gradients. Follow the lines from their common starting score of 221 on the small validation probe. Retaining real terms alone brought it down to 56. With both it reached 170. Without the real terms it finished at 325. The last drop in the middle line deserves attention. One real row landed in a batch of only sixteen. The full test gave the same endpoint ordering, and the two earlier checkpoints did too.""",
        """The M9 fork is a one-epoch conditional intervention within the historical 99% run. Every branch inherits the original 100 real and 9,900 synthetic row schedule. Zero the omitted numerator but keep the original effective-batch denominator; advances without a retained source have zero parameter update. Targets stay frozen throughout the fork. The 79 positions are 78 batches of 128 and one of 16. Step 78 on the mixed branch is 216.64 PPL; the tail reaches 170.45. The rounded one-decimal label 170.5 uses the raw unrounded number. Complete-test endpoints use 7,303 pairs and are 55.65, 164.41, 309.00 for real, both and synthetic. Both-source replay passed the historical tolerances. It is a numerical replay to tolerance, not a bitwise claim. The three independently evolving losses cannot be added or averaged to predict combined training.""",
        [FORK+"/per_update.csv",FORK+"/endpoints.csv","data/sgd_epoch_paths.csv","model_collapse/science/epoch_ablation.py"])

    p=page("The decoder and the real targets both mattered",46,"Bound the claim and propose one specific control.",True)
    p.text("title","The decoder and the real\ntargets both mattered",28,37,663,105,38,WHITE,SERIF,spacing=101)
    p.text("result","Sampling limited OPT’s rise in real-test perplexity.\nIn greedy SGD, rare real targets improved held-out prediction.",32,159,640,93,22,WHITE,spacing=109)
    p.text("boundary","One seed and ten cycles leave the long-run outcome open.",32,226,646,36,16,MINT)
    p.line("futureline",35,265,685,265,"#658D82",.9)
    p.text("nextlabel","NEXT EXPERIMENT",32,280,188,23,12,MINT,bold=True)
    p.text("next","Repeat the 99% run across shuffle seeds with the final rows weighted like full-batch rows.",32,307,642,66,21,MINT)
    p.notes(
        """The two experiments point to two decisions an engineer actually controls. With all synthetic OPT targets, changing how the targets were written changed the real-test outcome. In the separate greedy SGD setting, retaining real examples repeatedly corrected predictions on held-out text. One percent real still left substantial deterioration. These are ten-cycle trajectories from one seed. The next experiment I would run is a matched batch-weighting control. I would vary the shuffle seed and compare the current short final update with one that gives each row the weight of a full-batch row. That would test whether the size of the late correction survives changes in order and weighting.""",
        """Future experiment only. Keep model, decoder, data allocation, SGD rate and the 99% mixture fixed, pair orders across tail policies, evaluate the same complete test and fixed probe, and examine between-order variability. Independent training seeds and longer horizons remain necessary for broader claims. The effect of the real targets under pure sampling, the relative role of the optimizer itself and the causal contribution of specific repeated phrases remain unresolved.""",
        [DEC+"/metrics.csv",SGD+"/report.md",FORK+"/endpoints.csv",WEEKLY])

    add_backup(out,page,d,figs,sheet)
    return out


def add_backup(out, page, d, figs, sheet):
    p=page("The starting weights changed the WikiText result",0,"Compare pretrained reset, fixed-S₀ reset and continued weights.")
    p.header(size=28)
    p.text("sub","OPT on WikiText-2. Test perplexity after ten synthetic cycles.",29,72,661,37,18,MUTED)
    wt=lambda a,c=10:d.early_value("wikitext",a,c)
    rows=[["Student initialisation","Best validation epoch","Always keep epoch 5"],
          ["Original pretrained weights",f"{wt('pretrained_reset_best_validation'):.2f}","Unmeasured"],
          ["Fixed real-trained S₀",f"{wt('s0_reset_best_validation'):.2f}",f"{wt('s0_reset_final5_100pct_synthetic'):.2f}"],
          ["Previous checkpoint",f"{wt('continued_best_validation'):.2f}",f"{wt('continued_final5_100pct_synthetic'):.2f}"]]
    p.table("resets",rows,33,127,[268,190,191],[35,43,43,43])
    p.text("wikiresult","Repeated real-only training also reached 84.56. Its within-output four-gram repetition fell from 40.45% to 17.28%.",30,303,662,61,17.5,TEAL,bold=True)
    p.footer("Five epochs ran per synthetic cycle. The original-pretrained-reset experiment had its own earlier starting run.")
    p.notes("In a reset experiment the training targets can still carry a previous model’s history. The new student may start from original pretrained weights, the same real-trained model, or the preceding checkpoint. The largest terminal deterioration in this comparison occurred when continued weights retained epoch five every cycle. The WikiText real-only arm shows how perplexity and output repetition can move in different directions.",
            "Entries in the fixed-S₀ and continued pairs use a matched beginning under each named selection policy. The original pretrained-reset run is historical and separate. For Week 1, primary histories show best-validation selections of epochs 3, 1, 1, 1, 3, 2, 3, 1, 3, 2, 1 from G0 to G10. Week 2 continued and fixed-S₀ synthetic stages selected epoch 1. Distinguish five executed epochs from the selected epoch. WikiText optimisers restart each cycle. The repeated real-only reference uses final epoch five; with continued weights, the measured 0%, 20%, 50%, 100% synthetic endpoints were 84.56, 72.06, 62.71, 107.37. This finite real-pool ordering differs from the matched fresh-data sweep.",
            ["reports/20261020T211121Z-full/consistency_audit.json","reports/20261027T211852Z-full-reset-s0/report.md",WIKI+"/report.md",WIKIREAL+"/report.md","evidence/early_controls.md"])

    p=page("Repeated real text showed ordinary overfitting",0,"Show the fixed-data training and test signals in a 20-epoch control.")
    p.header(size=29)
    p.text("sub","The same 10,000 real FineWeb pairs, constant learning rate 5 × 10⁻⁶",29,72,661,39,18,MUTED)
    p.legend("lreal",38,119,"Complete real test",TEAL,235)
    p.chart("real20",figs["real20"],sheet,25,148,398,210)
    p.line("divide",439,124,439,350,RULE,.9)
    p.text("traincap","FIXED TRAINING LOSS",457,127,234,24,12,MUTED,bold=True)
    p.text("train","3.41 to 2.72",455,166,237,61,30,TEAL,SERIF)
    p.text("trainunits","Nats per target token,\ninitial to epoch 20",458,228,228,59,17,INK)
    p.text("min","Real-test perplexity reached its minimum of 28.35 at epoch 2.",458,294,225,68,16,MUTED)
    p.footer("Expanded vertical scale. Final test perplexity was 30.80, above the initial 29.18.")
    p.notes("The constant-rate repeated-real arm makes the direction of ordinary overfitting clear. Prediction on the exact real training chunk improves throughout the run. After its early minimum, real-test perplexity rises and eventually exceeds the pretrained baseline.",
            "Independent OPT run from pretrained weights, persistent AdamW, one fixed chunk, twenty terminal epochs and 1,580 updates at a constant 5e-6. Initial NLL on the fixed training chunk was 3.41101 and final 2.72309. The historical cosine repeated-real condition also differs in run length and hardware. The two protocols do not isolate the schedule's causal effect.",
            [REAL20+"/summary.json","data/early_controls.csv","evidence/early_controls.md"])

    p=page("The 99% SmolLM2 mixture was still drifting",0,"Expose the time dimension of the baseline-relative fraction comparison.")
    p.header(size=29)
    p.text("sub","Five-beam targets and AdamW. Expanded view of five measured mixtures.",29,72,662,37,18,MUTED)
    for i,(label,color) in enumerate([("0%",TEAL),("50%",BLUE),("80%",OCHRE),("95%",PURPLE),("99%",RUST)]):
        p.legend("l"+str(i),37+i*81,119,label,color,80)
    p.chart("trajectories",figs["mixture_zoom"],sheet,22,149,408,212.4)
    p.line("divide",443,122,443,350,RULE,.9)
    p.text("high","Higher fractions",460,138,224,44,23,INK,SERIF)
    p.text("hightext","At cycle 10, 99.9% synthetic reached 224.37 PPL and 100% reached 312.49, above the plotted range.",460,200,224,120,18,INK)
    p.footer("Legend gives the share of training rows with generated continuations. Baseline 17.97 on 7,303 real test pairs.")
    p.notes("Lower fractions can look indistinguishable when an all-synthetic trajectory sets the scale. This enlarged view separates them and shows the continued rise at 99% synthetic under this training recipe. The OPT 99% trajectory oscillated near 83 later in training, so the two time courses were not identical.",
            "The axis spans approximately 15–62 real-test perplexity. It includes all checkpoints for each of the five listed arms. The two omitted curves have much higher endpoints. No interpolation across mixture settings is implied. A decaying rate, one seed and a ten-cycle window limit extrapolation.",
            [SMOL+"/report.md","data/mixtures_decoders.csv"])

    p=page("Pooled diversity can hide repetition within an output",0,"Distinguish pooled and within-output measurements on the same 256 outputs.")
    p.header(size=26.5)
    p.text("sub","OPT, 100% five-beam targets. The same five-beam probe at each checkpoint.",29,73,662,36,17,MUTED)
    def val(c,k):return d.mix(OPT,"synthetic",c,k)
    metrics=[("Pooled token entropy","probe_token_entropy_nats",1,".2f"," nats"),
             ("Mean entropy within an output","probe_mean_within_entropy_nats",1,".2f"," nats"),
             ("Pooled distinct-2","probe_distinct_2",100,".1f","%"),
             ("Pooled distinct-3","probe_distinct_3",100,".1f","%"),
             ("Repeated four-gram windows within an output","probe_mean_within_repeated_4gram_rate",100,".1f","%")]
    rows=[["Statistic","Before training","Cycle 10"]]
    for label,key,scale,fmt,unit in metrics:
        rows.append([label]+[format(val(c,key)*scale,fmt)+unit for c in [0,10]])
    p.table("metrics",rows,33,121,[369,140,140],[31,35,35,35,35,35])
    p.text("meaning","Different outputs can repeat different words, raising pooled entropy.",30,337,657,31,17,TEAL,bold=True)
    p.footer("256 fixed validation prompts, 64 generated tokens each. N-grams stay within output boundaries.")
    p.notes("A pool can use a broader vocabulary while individual answers fall into loops. Here the observed token entropy across all outputs rose, while entropy within an answer fell. Pooled distinct-n and within-answer repeated four-grams answer different questions as well.",
            "Empirical entropy is computed from observed token frequencies, in nats. This is distinct from predictive entropy of the model's logits. Pooled distinct-n counts unique n-gram types divided by the total n-gram windows, after forming windows only within each sequence. Mean within-output repetition counts extra occurrences beyond the first in each 61-window output. No interpretation of semantic quality follows solely from these measures. All entries use the historical RTX PRO 4000 beam-trained arm's own M0 and M10 probe.",
            [DEC+"/metrics.csv","data/mixtures_decoders.csv","docs/metrics.md",METRICS])

    p=page("Two checkpoints finish the same prompt",0,"Show exact preselected snippets and the display-time decoder.")
    p.header(size=31)
    common=d.examples["conditions"]["greedy"]["outputs"][0]["prompt"]
    prompt="The VMAC meeting, part of a rigorous regulatory process"
    greedy=", is a meeting of the FDA's Veterinary Medicine Advisory Committee (VMAC) to consider a salmon"
    sampled=", will take place at the U.S. Fish and Wildlife Service (FWS) Fish and Wildlife Service (FWS)"
    assert common.endswith(prompt)
    for a,excerpt in [("greedy",greedy),("sampling",sampled)]:
        row=d.examples["conditions"][a]["outputs"][0]
        assert row["prompt"]==common and row["generated_continuation"].startswith(excerpt)
    p.text("promptlabel","END OF THE REAL PROMPT",30,82,652,25,12,MUTED,bold=True)
    p.text("prompt","“"+prompt+"”",29,108,658,52,23,INK,SERIF,italic=True)
    p.line("cut",32,170,687,170,RULE,.9)
    p.text("gl","Greedy training targets",29,186,317,37,20,RUST,bold=True)
    p.text("sl","Sampled training targets",371,186,316,37,20,OCHRE,bold=True)
    p.line("split",352,194,352,326,RULE,.9)
    p.text("gquote","“"+greedy+"…”",29,237,304,104,18.5,INK,SERIF)
    p.text("squote","“"+sampled+"…”",371,237,307,104,18.5,INK,SERIF)
    p.footer("First fixed probe prompt, cycle 10. Both outputs used five beams at display time. Ellipses mark truncation.")
    p.notes("These are short prefixes of the answers to the first preselected probe prompt, including the leading comma that connects to the prompt. It is possible to find a repetitive continuation even in the sampling-trained checkpoint. The aggregate target-set repetition and the full real test quantify different aspects of its behavior.",
            "The selection rule was fixed probe index 0, one of the first two examples saved in the decoder report. OPT M10 in both cases. The passage is model output on a regulatory topic and is not a verified account of the event. Original punctuation is retained inside the excerpts. Numeric repetition evidence uses all 256 probe outputs or all 10,000 training rows in the explicitly named scope.",
            ["data/sample_excerpts.json",DEC+"/examples.json",DEC+"/analysis_manifest.json"])

    p=page("Gradient direction and held-out benefit can differ",0,"Explain vector addition and why an intervention is necessary.")
    p.header(size=28)
    p.text("sub","Cycle 10 of the 99% synthetic SGD run",29,73,660,35,18,MUTED)
    eq="g = gR + gS"
    p.text("equation",eq,28,121,296,71,36,INK,SERIF,italic=True,
           spans=[(5,6,{"baselineOffset":"SUBSCRIPT"}),(10,11,{"baselineOffset":"SUBSCRIPT"})])
    p.text("eqdesc","The two vectors use the original batch denominator. Both component lengths and the angle between them determine the length of the sum.",30,208,290,99,17,INK)
    p.table("norms",[["Gradient","Mean norm"],["Real","0.297"],["Synthetic","0.485"],["Combined","0.534"]],
            349,121,[182,148],[33,37,37,37])
    p.text("adam","In a separate AdamW checkpoint test, the source vectors pointed partly in the same direction, yet including real terms improved the probe.",30,304,655,59,16,TEAL,bold=True)
    p.footer("Norms average all 79 updates. The median source cosine was −0.363 across steps containing both sources.")
    p.notes("A gradient has a direction and a length. The model adds the source-weighted vectors, and their lengths need not add. This explains how a source can change the direction of a step without supplying a corresponding share of its norm. The effect on held-out predictions still has to be evaluated.",
            "The real, synthetic and combined mean per-step norms are 0.297, 0.485 and 0.534. Mean norm under a perpendicular reference is 0.608. Across ten cycles 538 of 563 SGD steps containing both sources had a negative cosine. Historical SmolLM2 five-beam AdamW diagnostic before cycle 5 used a different full-source gradient and a separate 1,024-pair validation probe. Its cosine was +0.6395. Synthetic-only increased probe NLL by 0.001818 while the mixed step decreased NLL by 0.001022. A saved optimizer state, precision, training decoder and schedule differ from the SGD comparison. Conditional effects in any one probe need not sum because loss is nonlinear in weights.",
            [ADAM+"/report.md","data/sgd_adam_checkpoints.csv","data/sgd_diagnostics.csv","docs/metrics.md"])

    p=page("Lower SGD mixtures overshot, then partly recovered",0,"Show smaller changes on their own labelled linear scale.")
    p.header(size=27.5)
    p.text("sub","SmolLM2, greedy targets, constant learning rate 0.01",29,73,659,35,18,MUTED)
    for i,(label,color) in enumerate([("0% synthetic",TEAL),("50% synthetic",BLUE),("80% synthetic",OCHRE)]):
        p.legend("sgd"+str(i),36+i*132,119,label,color,130)
    p.chart("sgd",figs["sgd_zoom"],sheet,25,149,397,209.5)
    p.line("divide",440,122,440,350,RULE,.9)
    p.text("endhead","At cycle 10",457,130,225,44,23,INK,SERIF)
    p.text("end50","50% synthetic     18.59\n80% synthetic     19.71",457,190,235,77,17.5,INK,bold=True,spacing=116)
    p.text("more","The 80% arm reached 24.17 at cycle 2. Its endpoint hides that early rise.",457,277,234,75,16,MUTED)
    p.footer("Complete 7,303-pair real test. Expanded linear axis. The 99% and 100% endpoints were 164.41 and 1,408.61.")
    p.notes("Real examples supplied 93.3 percent of the mean batch loss at a 50/50 mixture and 87.5 percent when the real fraction was twenty percent at cycle ten. The step-by-step source effects remained sizable even when test performance changed relatively little.",
            "The 0%, 50% and 80% synthetic arms end at 17.73, 18.59 and 19.71 from 17.96. The axes here show only 17–25 PPL to resolve the lower-fraction curves. The 50% and 80% runs were executed in a separate campaign, with the same scientific recipe, bank and verified relevant implementation. Their real and synthetic conditional effects have opposing signs on the fixed 128-pair probe. These are finite trajectories.",
            [SGD_MORE+"/report.md","data/sgd_diagnostics.csv"])

    p=page("The complete test agreed across all three forks",0,"Verify whole-epoch endpoints on the complete test and explain batch order.")
    p.header(size=28.5)
    p.text("sub","SmolLM2, 7,303 held-out real pairs. All columns report complete-test perplexity.",29,73,659,38,17.5,MUTED)
    rows=[["Fork cycle","At start","Real only","Both sources","Synthetic only"]]
    for c in [3,6,10]:
        rows.append([str(c),f"{d.end(c,'both','historical_start_complete_test_ppl'):.2f}"]+
                    [f"{d.end(c,b):.2f}" for b in ["real","both","synthetic"]])
    p.table("endpoints",rows,33,123,[114,112,134,137,152],[35,39,39,39],
            colors={(r,c):[TEAL,PURPLE,RUST][c-2] for r in range(4) for c in [2,3,4]})
    p.text("tail","At cycles 6 and 10, one real row landed in the 16-row final batch. Its loss weight per row was eight times the weight in a 128-row batch.",30,301,655,63,17.5,INK)
    p.footer("Three independent one-epoch forks along one historical training trajectory. Each retains the original source weights.")
    p.notes("Each fork begins from the historical combined model immediately before the named cycle. The real-only branch gives the lowest complete-test perplexity at all three endpoints, the synthetic-only branch the highest. Inspecting a full independent test helps check that the small fixed validation probe gave a consistent ordering.",
            "Cycles 3, 6 and 10 begin at M2, M5 and M9. The three starting checkpoints are cases from one seed. Cycle 6 was inspected after an observed correction. The both-source replay passes a 1e-5 tolerance. On the 128-pair probe, the last mixed update moved 210.45 to 148.38 in cycle 6 and 216.64 to 170.45 in cycle 10. At cycle 10 the synthetic-only branch's own final step also lowered probe PPL from 338.49 to 325.44. Synthetic-only training still had the worst whole-epoch endpoint. Branches evolve at different weights, so averaging their curves or combining their endpoint deltas has no counterfactual interpretation.",
            [FORK+"/endpoints.csv",FORK+"/per_update.csv","data/sgd_epoch_endpoints.csv","model_collapse/science/epoch_ablation.py"])
