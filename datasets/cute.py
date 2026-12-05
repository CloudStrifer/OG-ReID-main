
import logging
logger = logging.getLogger(__name__)

from collections import defaultdict
import glob
import pathlib
import re
import os
import os.path as osp

from .bases import BaseImageDataset


class CUTE(BaseImageDataset):
    dataset_name = ""

    def __init__(self, root="", verbose=True, pid_begin=0, **kwargs):
        super(CUTE, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_name)
        self.train_dir, self.query_dir, self.gallery_dir = (
            self.dataset_dir,
            self.dataset_dir,
            self.dataset_dir,
        )

        self.pid_begin = pid_begin
        self.camid = defaultdict(int)
        train = query = gallery = self._process_dir(self.dataset_dir, relabel=True)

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
        """
        Process the CUTE dataset directory structure
        """
        img_paths = [
            path
            for path in pathlib.Path(dir_path).rglob("*")
            if path.is_file() and path.suffix.lower() == ".jpg"
        ]
        img_paths.sort()
        pattern = re.compile(r"(\w+-\w+_\w+)-.+\.jpg$")

        pid_container = set()
        for img_path in img_paths:
            pid = pattern.search(str(osp.basename(img_path))).groups()[0]
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in img_paths:
            pid = pattern.search(str(osp.basename(img_path))).groups()[0]
            if relabel:
                pid = pid2label[pid]
            else:
                pid = int(pid)
            self.camid[pid] += 1
            data.append((str(img_path), self.pid_begin + pid, self.camid[pid], 0))

        return data