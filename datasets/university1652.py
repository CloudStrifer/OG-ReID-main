
import logging
logger = logging.getLogger(__name__)

import glob
import pathlib
import re
import os
import json
import os.path as osp
from collections import defaultdict

from .bases import BaseImageDataset


# query data/University1652/test/query_drone/0710/image-01.jpeg
# gallery data/University1652/test/gallery_satellite/0710/image-01.jpeg
class University1652DS(BaseImageDataset):
    dataset_name = "University1652"

    def __init__(self, root="", verbose=True, pid_begin=0, **kwargs):
        super(University1652DS, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_name)
        self.train_dir = osp.join(self.dataset_dir, "train")
        self.query_dir = osp.join(self.dataset_dir, "test", "query_drone")
        self.gallery_dir = osp.join(self.dataset_dir, "test", "gallery_satellite")

        self.pid_begin = pid_begin
        train = self._process_dir(self.train_dir, camid=0, relabel=True)
        query = self._process_dir(self.query_dir, camid=0, relabel=False)
        gallery = self._process_dir(self.gallery_dir, camid=1, relabel=False)  

        if verbose:
            logger.info(f"=> {self.dataset_name} D->S dataset loaded")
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


    def _process_dir(self, dir_path, camid=0, relabel=True):
        img_paths = []
        for root, dirs, files in os.walk(dir_path, followlinks=True):
            for filename in files:
                path = pathlib.Path(root) / filename
                if path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    img_paths.append(str(path))
        img_paths.sort()

        pid_container = set()
        for img_path in img_paths:
            pid = int(os.path.basename(os.path.dirname(img_path)))
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in img_paths:
            pid = int(os.path.basename(os.path.dirname(img_path)))
            if relabel:
                pid = pid2label[pid]
            data.append((img_path, self.pid_begin + pid, camid, 0))

        return data


class University1652SD(BaseImageDataset):
    dataset_name = "University1652"

    def __init__(self, root="", verbose=True, pid_begin=0, **kwargs):
        super(University1652SD, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_name)
        self.train_dir = osp.join(self.dataset_dir, "train")
        self.query_dir = osp.join(self.dataset_dir, "test", "query_satellite")
        self.gallery_dir = osp.join(self.dataset_dir, "test", "gallery_drone")

        self.pid_begin = pid_begin
        train = self._process_dir(self.train_dir, camid=0, relabel=True)
        query = self._process_dir(self.query_dir, camid=0, relabel=False)
        gallery = self._process_dir(self.gallery_dir, camid=1, relabel=False)  

        if verbose:
            logger.info(f"=> {self.dataset_name} S->D dataset loaded")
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


    def _process_dir(self, dir_path, camid=0, relabel=True):
        img_paths = []
        for root, dirs, files in os.walk(dir_path, followlinks=True):
            for filename in files:
                path = pathlib.Path(root) / filename
                if path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    img_paths.append(str(path))
        img_paths.sort()

        pid_container = set()
        for img_path in img_paths:
            pid = int(os.path.basename(os.path.dirname(img_path)))
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in img_paths:
            pid = int(os.path.basename(os.path.dirname(img_path)))
            if relabel:
                pid = pid2label[pid]
            data.append((img_path, self.pid_begin + pid, camid, 0))

        return data