from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


def evaluate_report(reference, generated): #تقرير مرجعي صحيح، تقرير التي ولده اللاما

    reference_tokens = reference.lower().split()
    generated_tokens = generated.lower().split()

    bleu = sentence_bleu(
        [reference_tokens],
        generated_tokens,
        smoothing_function=SmoothingFunction().method1
    )

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    scores = scorer.score(reference, generated)

    return {
        "BLEU": bleu,
        "ROUGE-1": scores["rouge1"].fmeasure,
        "ROUGE-2": scores["rouge2"].fmeasure,
        "ROUGE-L": scores["rougeL"].fmeasure
    }