#!/bin/bash
#
# Retrain top-5 val-loss noisy pk+pgm sweep hparams at fiducial kpgm0.25,
# then run SHAMe OOD + CV-mean tests.
#
# Usage:
#   bash submit_inf_train_test_topn_pkpgm.sh
#
set -euo pipefail

code_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${code_dir}"
cd ..
mkdir -p logs "${code_dir}/../configs/configs_train" "${code_dir}/../configs/configs_test"
N_BEST=3

. ~/load_modules.sh
#source /scicomp/builds/Rocky/8.7/Common/software/Anaconda3/2023.03-1/etc/profile.d/conda.sh
#conda activate benv

manifest=$(mktemp)
python - <<PY
import shutil
from pathlib import Path

import paths
from generate_config_inference import (
    DEFAULT_CONFIGS_TEST_DIR,
    DEFAULT_CONFIGS_TRAIN_DIR,
    build_config_tag_test,
    build_tag_data,
    generate_test_config_from_preset,
    generate_train_config,
    resolve_test_scenario_tags,
    resolve_train_tag_bundle,
)

n_best = ${N_BEST}
stats = ["pk"]
masks = [""]
tag_sweep = "-zspacel2rand20"
tag_params = "_p5_n10000"
noise_mode = "noisy"
n_train = 10000
bx = 32
tag_mock = "_nbar0.00022"
data_mode = "muchisimocks"

train = resolve_train_tag_bundle(tag_params, noise_mode)
tag_data = build_tag_data(
    data_mode, stats, masks, train["tag_params"], train["tag_biasparams"], train["tag_noise"]
)
base_inf = tag_data + f"_rp_bx{bx}_ntrain{n_train}"
tag_data_test_ood = "_shame_" + "_".join(stats) + "".join(masks) + tag_mock
cv = resolve_test_scenario_tags("fixed_cosmo_shame_mean", noise_mode, "_shame_p0_n1000")
tag_data_test_cv = build_tag_data(
    data_mode,
    stats,
    masks,
    "_shame_p0_n1000",
    cv["tag_biasparams_test"],
    cv["tag_noise_test"],
)

results_sbi = Path(paths.DIR_RESULTS) / "results_sbi"
lines = []
for n in range(n_best):
    generate_train_config(
        overwrite=True,
        statistics=stats,
        tags_mask=masks,
        n_train=n_train,
        bx=bx,
        data_mode=data_mode,
        run_mode="best",
        tag_sweep=tag_sweep,
        nth_best_run=n,
        **train,
    )
    generate_test_config_from_preset(
        "ood",
        tag_params=tag_params,
        noise_mode=noise_mode,
        overwrite=True,
        statistics=stats,
        n_train=n_train,
        bx=bx,
        tags_mask=masks,
        tag_sweep=tag_sweep,
        nth_best_run=n,
        use_retrained_nbest=True,
        tag_mock=tag_mock,
    )
    generate_test_config_from_preset(
        "fixed_cosmo_shame_mean",
        tag_params=tag_params,
        noise_mode=noise_mode,
        overwrite=True,
        statistics=stats,
        n_train=n_train,
        bx=bx,
        tags_mask=masks,
        tag_sweep=tag_sweep,
        nth_best_run=n,
        use_retrained_nbest=True,
    )
    tag_inf = f"{base_inf}_best{tag_sweep}_nbest{n}"
    tag_test_ood = build_config_tag_test(
        tag_inf, tag_data_test_ood, data_mode, "shame", stats, masks,
        evaluate_mean=False, nth_best_run=n,
    )
    tag_test_cv = build_config_tag_test(
        tag_inf, tag_data_test_cv, data_mode, data_mode, stats, masks,
        evaluate_mean=True, nth_best_run=n,
    )
    dir_sbi = results_sbi / f"sbi{tag_inf}"
    fn_train = Path(DEFAULT_CONFIGS_TRAIN_DIR) / f"config{tag_inf}.yaml"
    fn_ood = Path(DEFAULT_CONFIGS_TEST_DIR) / f"config{tag_test_ood}.yaml"
    fn_cv = Path(DEFAULT_CONFIGS_TEST_DIR) / f"config{tag_test_cv}.yaml"
    fn_post = dir_sbi / "posterior.p"
    fn_samples_ood = dir_sbi / f"samples_test{tag_data_test_ood}_pred.npy"
    fn_samples_cv = dir_sbi / f"samples_test{tag_data_test_cv}_mean_pred.npy"

    for p, kind in ((fn_train, "train"), (fn_ood, "ood"), (fn_cv, "cv")):
        if not p.is_file():
            raise SystemExit(f"missing {kind} config: {p}")
    lines.append(
        "|".join(
            [
                str(n),
                tag_inf,
                str(fn_train),
                str(fn_ood),
                str(fn_cv),
                str(fn_post),
                str(fn_samples_ood),
                str(fn_samples_cv),
            ]
        )
    )
    print(f"nbest{n} tag_inf={tag_inf}")
    print(f"  train {fn_train.name}")
    print(f"  ood   {fn_ood.name}")
    print(f"  cv    {fn_cv.name}")

Path("${manifest}").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

echo "manifest=${manifest}"

while IFS='|' read -r n tag_inf fn_train fn_ood fn_cv fn_post fn_samples_ood fn_samples_cv; do
    [[ -z "${n}" ]] && continue
    if [[ -f "${fn_post}" ]]; then
        echo "[nbest${n}] posterior exists, skip train — ${fn_post}"
    else
        echo "[nbest${n}] train — ${fn_train}"
        python -u run_inference.py --config-train="${fn_train}"
        echo "[nbest${n}] train done — ${fn_train}"
    fi
    
    if [[ -f "${fn_samples_ood}" ]]; then
        echo "[nbest${n}] ood samples exist, skip test — ${fn_samples_ood}"
    else
        echo "[nbest${n}] test ood — ${fn_ood}"
        python -u run_inference.py --config-test="${fn_ood}" --batch-timeout-seconds=180
        echo "[nbest${n}] test ood done — ${fn_ood}"
    fi

    if [[ -f "${fn_samples_cv}" ]]; then
        echo "[nbest${n}] cv samples exist, skip test — ${fn_samples_cv}"
    else
        echo "[nbest${n}] test cv — ${fn_cv}"
        python -u run_inference.py --config-test="${fn_cv}" --batch-timeout-seconds=300
        echo "[nbest${n}] test cv done — ${fn_cv}"
    fi
done < "${manifest}"

rm -f "${manifest}"
echo "done"