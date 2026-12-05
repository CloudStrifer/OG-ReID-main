
import logging
logger = logging.getLogger(__name__)

import os.path as osp
import pathlib
import pickle as pkl
import re
from collections import defaultdict

from .bases import BaseImageDataset


class Wildlife71(BaseImageDataset):
    dataset_name = ""
    animal_name: str = None

    def __init__(self, root="", verbose=True, pid_begin=0, **kwargs):
        super(Wildlife71, self).__init__()
        assert (
            self.animal_name is not None
        ), "Please specify animal_name for the dataset."
        self.dataset_dir = osp.join(root, self.dataset_name)

        self.train_dir = self.query_dir = self.gallery_dir = osp.join(
            self.dataset_dir, "train", self.animal_name
        )

        self.pid_begin = pid_begin
        self.camid = defaultdict(int)
        train = self._process_dir(self.train_dir, relabel=True)
        self.camid = defaultdict(int)  # reset camid for query/gallery
        query = gallery = self._process_dir(self.query_dir, relabel=False)

        if verbose:
            logger.info(f"=> {self.dataset_name} dataset loaded")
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
        img_paths = [
            str(path)
            for path in pathlib.Path(dir_path).rglob("*")
            if path.is_file() and path.suffix.lower() == ".jpg"
        ]
        img_paths.sort()
        pattern = re.compile(r"(\d+)_\d+_(\d+).jpg$")

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, *_ = map(int, pattern.search(osp.basename(img_path)).groups())
            if pid == -1:
                continue  # junk images are just ignored
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in sorted(img_paths):
            pid, *_ = map(int, pattern.search(osp.basename(img_path)).groups())
            if pid == -1:
                continue  # junk images are just ignored
            if relabel:
                pid = pid2label[pid]
            self.camid[pid] += 1
            data.append((img_path, self.pid_begin + pid, self.camid[pid], 0))

        return data


# fmt: off
wildlife_names = ["alligator", "angoragoat", "antelope", "appaloosa", "arabiancamel",
                        "asiancrocodile", "beetle", "belgianhare", "bezoargoat", "bighorn",
                        "bovine", "buzzard", "canadaporcupine", "carabao", "cheetah", "cheviot",
                        "chiacoanpeccary", "cockroach", "cotswold", "crab", "cryptoprocta",
                        "dallsheep", "deer", "elk", "europeanhare", "earwig", "forestgoat",
                        "giantpanda", "gorilla", "guanaco", "hermitcrab", "hog-nosedskunk",
                        "ibex", "irishterrier", "kanchil", "kitty", "koala", "leopard", "lion",
                        "long-tailedporcupine", "malayantapir", "marineiguana", "medusa",
                        "millipede", "morgan", "mountainbeaver", "mountaingoat", "mouflon",
                        "pacificwalrus", "peba", "penguin", "pheasant", "pinto", "redsquirrel",
                        "serow", "slothbear", "snowleopard", "spider", "treeshrew", "virginiadeer",
                        "whiteelephant", "whiterhinoceros", "wisent", "wombat", "woollybearmoth"]

for wildlife in wildlife_names:
    class_name = wildlife.capitalize()
    globals()[class_name] = type(
        class_name,
        (Wildlife71,),
        {"animal_name": wildlife}
    )

del wildlife_names, wildlife, class_name
# fmt: on


class AllWildlife(BaseImageDataset):
    dataset_name = ""

    def __init__(self, root="", verbose=True, pid_begin=0, **kwargs):
        super(AllWildlife, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_name)

        self.pid_begin = pid_begin
        self.train_dir = self.query_dir = self.gallery_dir = osp.join(self.dataset_dir, "partitions.pkl")
        
        self.camid = defaultdict(int)
        train = query = gallery = self._process_dir(self.train_dir)

        self.train, self.query, self.gallery = train, query, gallery

        if verbose:
            logger.info(f"=> AllWildlife dataset loaded")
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

    def _process_dir(self, dir_path):
        with open(dir_path, "rb") as f:
            partitions = pkl.load(f)
        img_paths = partitions["train_im_names"]
        img_paths.sort()
        pattern = re.compile(r".+/(.+/\d+)_\d+_\d+.jpg$")

        pid_container = set()
        for img_path in sorted(img_paths):
            pid = pattern.search(img_path).groups()[0]
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in sorted(img_paths):
            pid = pattern.search(img_path).groups()[0]
            pid = pid2label[pid]
            self.camid[pid] += 1
            data.append((osp.join(self.dataset_dir, img_path), self.pid_begin + pid, self.camid[pid], 0))

        return data