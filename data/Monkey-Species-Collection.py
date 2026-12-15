# Copyright 2020 The HuggingFace Datasets Authors and the current dataset script contributor.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Collection of 10 monkey species images for fine-grain classification."""

import datasets
import numpy as np
import pandas as pd
from pathlib import Path
import os

_CITATION = """\
@misc{kaggle-10-monkey-species,
  title={Kaggle: 10 Monkey Species},
  howpublished={\\url{https://www.kaggle.com/datasets/slothkong/10-monkey-species}},
  note = {Accessed: 2022-05-30},
}
"""

_DESCRIPTION = """\
This dataset is intended as a test case for fine-grain classification tasks (10 different kinds of monkey species). The dataset consists of almost 1400 JPEG images grouped into two splits - training and validation. Each split contains 10 categories labeled as n0~n9, each corresponding a species from [Wikipedia's monkey cladogram](https://en.wikipedia.org/wiki/Monkey). Images were downloaded with help of the [googliser](https://github.com/teracow/googliser) open source code.


| Label | Latin Name            | Common Name               | Train Images | Validation Images |
| ----- | --------------------- | ------------------------- | ------------ | ----------------- |
| n0    | alouatta_palliata     | mantled_howler            | 131          | 26                |
| n1    | erythrocebus_patas    | patas_monkey              | 139          | 28                |
| n2    | cacajao_calvus        | bald_uakari               | 137          | 27                |
| n3    | macaca_fuscata        | japanese_macaque          | 152          | 30                |
| n4    | cebuella_pygmea       | pygmy_marmoset            | 131          | 26                |
| n5    | cebus_capucinus       | white_headed_capuchin     | 141          | 28                |
| n6    | mico_argentatus       | silvery_marmoset          | 132          | 26                |
| n7    | saimiri_sciureus      | common_squirrel_monkey    | 142          | 28                |
| n8    | aotus_nigriceps       | black_headed_night_monkey | 133          | 27                |
| n9    | trachypithecus_johnii | nilgiri_langur            | 132          | 26                |


This collection includes the following GTZAN variants:
* original (images are 400x300 px or larger; ~550 MB)
* downsized (images are downsized to 224x224 px; ~40 MB)
"""

_HOMEPAGE = "https://www.kaggle.com/datasets/slothkong/10-monkey-species"

_LICENSE = "cc0-1.0"

_URLS = {
    "original": "https://ibm.ent.box.com/index.php?rm=box_download_shared_file&shared_name=lseef94g6rffpaglu3utaymxz2rxhhaa&file_id=f_964180830136",
    "downsized": "https://ibm.ent.box.com/index.php?rm=box_download_shared_file&shared_name=54cs8vful7qcc14i62xz3x5lwmrt5252&file_id=f_964180827736",
}

LABELS = [
    "Mantled howler (Alouatta palliata)",
    "Patas monkey (Erythrocebus patas)",
    "Bald uakari (Cacajao calvus)",
    "Japanese macaque (Macaca fuscata)",
    "Pygmy marmoset (Cebuella pygmaea)",
    "Colombian white-faced capuchin (Cebus capucinus)",
    "Silvery marmoset (Mico argentatus)",
    "Common squirrel monkey (Saimiri sciureus)",
    "Black headed night monkey (Aotus nigriceps)",
    "Nilgiri langur (Trachypithecus johnii)"
]


class MonkeySpeciesCollection(datasets.GeneratorBasedBuilder):
    """Collection of 10 monkey species images for fine-grain classification."""

    VERSION = datasets.Version("1.0.0")

    BUILDER_CONFIGS = [
        datasets.BuilderConfig(name="original", version=VERSION, description="Original JPEG files: images are 400x300 px or larger; ~550 MB"),
        datasets.BuilderConfig(name="downsized", version=VERSION, description="Downsized JPEG files: images are downsized to 224x224 px; ~40 MB"),
    ]

    DEFAULT_CONFIG_NAME = "original"

    def _info(self):
        features = datasets.Features(
            {
                "image": datasets.Image(),
                "label": datasets.ClassLabel(names=LABELS)
            }
        )
        supervised_keys = ("image", "label")
        
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=features,
            supervised_keys=supervised_keys,
            homepage=_HOMEPAGE,
            license=_LICENSE,
            citation=_CITATION,
        )

    def _split_generators(self, dl_manager):
        url = _URLS[self.config.name]
        data_dir = dl_manager.download_and_extract(url)

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "filepath": os.path.join(data_dir, "training", "training"),
                    "split": "train",
                },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={
                    "filepath": os.path.join(data_dir, "validation", "validation"),
                    "split": "test",
                },
            ),
        ]

    def _generate_examples(self, filepath, split):
        paths = list(Path(filepath).glob("**/*.jpg"))
        data = []

        for path in paths:
            species_folder = str(path).split("/")[-2]
            index = int(species_folder[1])
            label = LABELS[index]
            data.append({"file": str(path), "label": label})

        df = pd.DataFrame(data)
        df.sort_values("file", inplace=True)

        for idx_, row in df.iterrows():
            yield idx_, {
                "image": row["file"],
                "label": row["label"]
            }
