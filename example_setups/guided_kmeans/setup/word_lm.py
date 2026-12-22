"""
Word LMs for the word decode: the official LibriSpeech 4-gram (as a RASR LM image) or the pruned
trigram "tgsmall" of ``gmm/scratch_960h``.
"""

from typing import Optional

from sisyphus import tk

from i6_core import rasr
from i6_core.lm.lm_image import CreateLmImageJob
from i6_core.text.processing import PipelineJob
from i6_core.tools.download import DownloadJob

from i6_experiments.common.datasets.librispeech.language_model import get_arpa_lm_dict

from i6_experiments.example_setups.guided_kmeans import tools
from i6_experiments.example_setups.guided_kmeans.setup.librasr_recognition import create_word_lexicon

WORD_LMS = ("4gram", "tgsmall")
TGSMALL_URL = "https://www.openslr.org/resources/11/3-gram.pruned.1e-7.arpa.gz"
#: lm-util of the decoding build, for the LM image.
LM_UTIL = tk.Path(tools.RASR_PATH_HMM_STATES.get_path() + "/lm-util.linux-x86_64-standard",
                  hash_overwrite="RASR_PATH_HMM_STATES/lm-util")


def word_lm(kind: str = "tgsmall") -> tk.Path:
    """The word LM (ARPA); the 4-gram unpacked, since RASR's gzip reader stops at 4 GiB."""
    if kind == "4gram":
        return PipelineJob(get_arpa_lm_dict()["4gram"], [], zip_output=False).out
    job = DownloadJob(TGSMALL_URL, target_filename="3-gram.pruned.1e-7.arpa.gz")
    job.add_alias("datasets/LibriSpeech/lm/3-gram.pruned.1e-7")
    return job.out_file


def word_lm_image(kind: str) -> Optional[tk.Path]:
    """RASR image of the word LM, shared by the decode's workers; None for tgsmall."""
    if kind == "tgsmall":
        return None
    crp = rasr.CommonRasrParameters()
    crp.lexicon_config = rasr.RasrConfig()
    crp.lexicon_config.file = create_word_lexicon()
    crp.lexicon_config.normalize_pronunciation = False
    crp.language_model_config = rasr.RasrConfig()
    crp.language_model_config.type = "ARPA"
    crp.language_model_config.file = word_lm(kind)
    crp.language_model_config.scale = 1.0
    crp.lm_util_exe = LM_UTIL
    # unhashed; the 4-gram needed 6.1 GB
    job = CreateLmImageJob(crp, mem=12)
    job.add_alias(f"guided_kmeans/word_lm/{kind}_image")
    return job.out_image
