
import logging
logger = logging.getLogger(__name__)

import os.path as osp
import re
from collections import defaultdict

import pandas as pd

from .bases import BaseImageDataset


class Petface(BaseImageDataset):
    dataset_name = "PetFace"
    animal_name: str = None

    def __init__(
        self, root="", verbose=True, pid_begin=0, limited_train: bool = False, **kwargs
    ):
        super(Petface, self).__init__()
        assert (
            self.animal_name is not None
        ), "Please specify animal_name for the dataset."
        self.dataset_dir = osp.join(root, self.dataset_name)
        self.limited_train = limited_train

        self.train_dir = osp.join(
            self.dataset_dir, "split", self.animal_name, "train.csv"
        )
        self.query_dir = osp.join(
            self.dataset_dir, "split", self.animal_name, "test.txt"
        )
        self.gallery_dir = osp.join(
            self.dataset_dir, "split", self.animal_name, "test.txt"
        )

        self.pid_begin = pid_begin
        self.camid = defaultdict(int)
        train = self._process_dir(self.train_dir, relabel=True)
        self.camid = defaultdict(int)  # reset camid for query/gallery
        query = gallery = self._process_dir(self.query_dir, relabel=False)

        if verbose:
            logger.info(f"=> {self.dataset_name}[{self.animal_name}] dataset loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train, self.query, self.gallery = train, query, gallery

        (
            self.num_train_pids,
            self.num_train_imgs,
            self.num_train_cams,
            self.num_train_views,
        ) = self.get_imagedata_info(self.train)
        (
            self.num_query_pids,
            self.num_query_imgs,
            self.num_query_cams,
            self.num_query_views,
        ) = self.get_imagedata_info(self.query)
        (
            self.num_gallery_pids,
            self.num_gallery_imgs,
            self.num_gallery_cams,
            self.num_gallery_views,
        ) = self.get_imagedata_info(self.gallery)

    def _process_dir(self, dir_path, relabel=False):
        img_paths = []
        if dir_path.endswith(".csv"):
            file_names = pd.read_csv(dir_path)["filename"]
            img_paths.extend(
                [osp.join(self.dataset_dir, "images", f) for f in file_names]
            )
            if self.limited_train:
                img_paths = img_paths[: min(1000, len(img_paths))]
        elif dir_path.endswith(".txt"):
            with open(dir_path, "r") as f:
                file_names = f.readlines()
            img_paths.extend(
                [osp.join(self.dataset_dir, "images", f.strip()) for f in file_names]
            )
        img_paths.sort()
        pattern = re.compile(r".*/(\d+)/\d+.png")

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, *_ = map(int, pattern.search(img_path).groups())
            if pid == -1:
                continue  # junk images are just ignored
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in sorted(img_paths):
            pid, *_ = map(int, pattern.search(img_path).groups())
            if pid == -1:
                continue  # junk images are just ignored
            if relabel:
                pid = pid2label[pid]
            self.camid[pid] += 1
            data.append((img_path, self.pid_begin + pid, self.camid[pid], 0))

        return data


pet_names = ["cat", "chimp", "chinchilla", "degus", "dog",
             "ferret", "guineapig", "hamster", "hedgehog",
             "javasparrow", "parakeet", "pig", "rabbit"]

for pet in pet_names:
    cls_name = pet.capitalize()
    globals()[cls_name] = type(
        cls_name,
        (Petface,),
        {"animal_name": pet},
    )

del pet, cls_name, pet_names


class AllPetFace(BaseImageDataset):
    dataset_name = "PetFace"
    # fmt: off
    __all_pets__ = [ "chimp", "chinchilla", "degus",
                    "ferret", "guineapig", "hamster", "hedgehog",
                    "javasparrow", "parakeet", "pig", "rabbit"]

    def __init__(
        self, root="", verbose=True, pid_begin=0, limited_train: bool = True, **kwargs
    ):
        super(AllPetFace, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_name)
        self.limited_train = limited_train

        self.pid_begin = pid_begin
        self.train = []
        self.query = []
        self.gallery = []
        pid_offset_train = 0

        self.pid_offset_test = 0
        for animal in self.__all_pets__:
            dataset = globals()[animal.capitalize()](
                root=root,
                verbose=False,
                pid_begin=self.pid_begin + pid_offset_train,
                limited_train=self.limited_train,
            )
            self.train.extend(dataset.train)
            query = gallery = self.__process_test(dataset.query, dataset.gallery)
            self.query.extend(query)
            self.gallery.extend(gallery)
            pid_offset_train += dataset.num_train_pids

        if verbose:
            logger.info(f"=> AllPetFace dataset loaded")
            self.print_dataset_statistics(self.train, self.query, self.gallery)

        (
            self.num_train_pids,
            self.num_train_imgs,
            self.num_train_cams,
            self.num_train_views,
        ) = self.get_imagedata_info(self.train)
        (
            self.num_query_pids,
            self.num_query_imgs,
            self.num_query_cams,
            self.num_query_views,
        ) = self.get_imagedata_info(self.query)
        (
            self.num_gallery_pids,
            self.num_gallery_imgs,
            self.num_gallery_cams,
            self.num_gallery_views,
        ) = self.get_imagedata_info(self.gallery)

    def __process_test(self, query, gallery):
        assert query == gallery, "Query and gallery must be the same in AllPets"
        test_new = []
        relabel_pid = dict()
        pid_offset = 0
        for data in query:
            img_path, pid, camid, viewid = data
            if pid not in relabel_pid:
                relabel_pid[pid] = pid_offset
                pid_offset += 1
            test_new.append(
                (img_path, relabel_pid[pid] + self.pid_offset_test, camid, viewid)
            )
        self.pid_offset_test += pid_offset
        return test_new