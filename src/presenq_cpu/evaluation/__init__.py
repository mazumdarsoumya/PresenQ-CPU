"""Splits, models, metrics and tests of the study under one name, as the experiment programs use them."""
from presenq_cpu.classifiers.linear import GROUPS, fit, inner_log_loss, matrix
from presenq_cpu.evaluation.cross_validation import run_cv
from presenq_cpu.evaluation.metrics import _f1_from_cm, ece, score
from presenq_cpu.evaluation.splits import actor_folds, held_out_actors
from presenq_cpu.statistics.paired import compare, sign_flip_p
from presenq_cpu.utils.ravdess import LABELS

__all__ = ["GROUPS", "LABELS", "_f1_from_cm", "actor_folds", "compare", "ece", "fit", "held_out_actors", "inner_log_loss", "matrix", "run_cv", "score", "sign_flip_p"]
