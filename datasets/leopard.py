
import logging
logger = logging.getLogger(__name__)

import glob
import re
import os.path as osp

from collections import defaultdict

from .bases import BaseImageDataset


class Leopard(BaseImageDataset):
    dataset_name =''

    def __init__(self, root="", verbose=True, pid_begin=0, **kwargs):
        super(Leopard, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_name)
        self.train_dir = osp.join(self.dataset_dir, "train")
        self.query_dir = osp.join(self.dataset_dir, "test")
        self.gallery_dir = osp.join(self.dataset_dir, "test")

        self.pid_begin = pid_begin
        self.camid = defaultdict(int)
        train = self._process_dir(self.train_dir, relabel=True)
        query = gallery = self._process_dir(self.query_dir, relabel=False)

        if verbose:
            logger.info(f"=> {self.dataset_name} dataset loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train, self.query, self.gallery = train, query, gallery
        (
            self.num_train_pids,
            self.num_train_imgs,
            self.num_train_cams,
            self.num_train_vids,
        ) = self.get_imagedata_info(self.train)
        (
            self.num_query_pids,
            self.num_query_imgs,
            self.num_query_cams,
            self.num_query_vids,
        ) = self.get_imagedata_info(self.query)
        (
            self.num_gallery_pids,
            self.num_gallery_imgs,
            self.num_gallery_cams,
            self.num_gallery_vids,
        ) = self.get_imagedata_info(self.gallery)

    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, "*.jpg"))
        img_paths.sort()
        pattern = re.compile(r"([-\d]+)_c(\d)")

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, _ = map(int, pattern.search(img_path).groups())
            if pid == -1:
                continue  # junk images are just ignored
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            if pid == -1:
                continue  # junk images are just ignored
            if relabel:
                pid = pid2label[pid]
            self.camid[pid] += 1
            data.append((img_path, self.pid_begin + pid, self.camid[pid], 0))

        return data