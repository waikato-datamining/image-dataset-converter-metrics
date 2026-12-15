import abc
import logging
import numpy as np
from typing import Dict, Optional, Union, Tuple, Any, List

from idc.api import COCOAnnotations
from idc.metrics.api import ImagePairList
from idc.metrics.statistic import DatasetStatisticFilter, DatasetStatistic, DatasetStatisticList
from idc.metrics.statistic import ImageStatisticFilter, ImageStatistic, ImageStatisticList
from kasperl.api import make_list
from seppl import Plugin


def prepare_mscoco_data(data: ImagePairList, logger: logging.Logger = None) -> Tuple[Optional[COCOAnnotations], Optional[COCOAnnotations], Optional[Dict[str, Any]]]:
    """
    Processes the image pairs and returns the tuple of MSCOCO annotations, MSCOCO predictions, class lookup and image lookup.

    list of dicts, one per image

    :param data: the image pairs to use
    :type data: ImagePairList
    :param logger: optional logger instance to use
    :type logger: logging.Logger
    :return: the tuple of annotations, predictions, class lookup, image lookup
    :rtype: tuple
    """
    classes = set()
    for pair in make_list(data):
        if pair.annotation.has_annotation() and pair.prediction.has_annotation():
            classes.update(pair.annotation.annotation.layers.keys())
            classes.update(pair.prediction.annotation.layers.keys())
    classes = sorted(list(classes))
    if logger is not None:
        logger.info("%d classes: %s" % (len(classes), ", ".join(classes)))

    if len(classes) > 0:
        image_lookup = dict()
        category_lookup = dict()
        for i, cls in enumerate(classes):
            category_lookup[cls] = i
        anns = COCOAnnotations(image_lookup, category_lookup)
        preds = COCOAnnotations(image_lookup, category_lookup)
        for pair in make_list(data):
            if pair.annotation.has_annotation() and pair.prediction.has_annotation():
                anns.append_image(pair.annotation)
                anns.append_annotations(pair.annotation)
                preds.append_image(pair.prediction)
                preds.append_annotations(pair.prediction)

        anns.finalize()
        preds.finalize()
        return anns, preds, {"categories": category_lookup, "images": image_lookup}

    return None, None, None


def prepare_tensor_data(data: ImagePairList, logger: logging.Logger = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """
    Generates a 4D tensors from each image segmentation pair, one for the annotation and one for the prediction
    (B*W*H*N: BATCH=#images, WIDTH, HEIGHT, CLASSES).

    :param data: the image pairs to use
    :type data: ImagePairList
    :param logger: optional logger instance to use
    :type logger: logging.Logger
    :return: the tuple of annotations, predictions, class lookup
    :rtype: tuple
    """
    classes = dict()
    for pair in make_list(data):
        if pair.annotation.has_annotation() and pair.prediction.has_annotation():
            for i, label in enumerate(pair.annotation.annotation.labels):
                classes[i] = label
            break
    if logger is not None:
        logger.info("%d classes: %s" % (len(classes), str(classes)))

    anns = []
    preds = []
    for pair in make_list(data):
        if pair.annotation.has_annotation() and pair.prediction.has_annotation():
            ann = []
            pred = []
            for label in pair.annotation.annotation.labels:
                if label in pair.annotation.annotation.layers:
                    ann.append(pair.annotation.annotation.layers[label])
                else:
                    ann.append(np.zeros(pair.annotation.image_size, np.uint8))
                if label in pair.prediction.annotation.layers:
                    pred.append(pair.prediction.annotation.layers[label])
                else:
                    pred.append(np.zeros(pair.prediction.image_size, np.uint8))
            anns.append(np.stack(ann, axis=-1))
            preds.append(np.stack(pred, axis=-1))

    anns = np.stack(anns, axis=0)
    preds = np.stack(preds, axis=0)

    return anns, preds, {"categories": classes}


class ImageSegmentationStatistic(Plugin, abc.ABC):
    """
    Mixin for image segmentation statistics.
    """
    pass


class ImageSegmentationDatasetStatistic(DatasetStatisticFilter, ImageSegmentationStatistic, abc.ABC):
    """
    Ancestor for image segmentation statistics (per dataset).
    """

    def _statistic_name(self):
        """
        Returns the name for the statistic in the output.

        :return: the name
        :rtype: str
        """
        raise NotImplementedError()

    def calculate(self, anns, preds, meta=None) -> Union[DatasetStatistic, DatasetStatisticList]:
        """
        Calculates the statistic from the tensors with annotations and predictions.

        :param anns: the list of annotations
        :param preds: the list of predictions
        :param meta: optional meta-data that is required for the calculation (domain-specific)
        :return: the generated statistic(s)
        :rtype: DatasetStatistic or DatasetStatisticList
        """
        raise NotImplementedError()


class ImageSegmentationImageStatistic(ImageStatisticFilter, ImageSegmentationStatistic, abc.ABC):
    """
    Ancestor for image segmentation statistics (per image).
    """

    def _statistic_name(self):
        """
        Returns the name for the statistic in the output.

        :return: the name
        :rtype: str
        """
        raise NotImplementedError()

    def calculate(self, anns, preds, meta=None) -> Union[ImageStatistic, ImageStatisticList]:
        """
        Calculates the statistic from the tensors with annotations and predictions.

        :param anns: the list of annotations
        :param preds: the list of predictions
        :param meta: optional meta-data that is required for the calculation (domain-specific)
        :return: the generated statistic(s)
        :rtype: ImageStatistic
        """
        raise NotImplementedError()


class MSCOCOImageSegmentationDatasetStatistic(ImageSegmentationDatasetStatistic, abc.ABC):
    """
    Ancestor for image segmentation statistics using MSCOCO.
    """

    def _prepare_data(self, data) -> Tuple[Optional[COCOAnnotations], Optional[COCOAnnotations], Optional[Dict[str, Any]]]:
        """
        Processes the image pairs and returns the tuple of MSCOCO annotations, MSCOCO predictions, class lookup and image lookup.

        :param data: the image pairs to use
        :type data: ImagePairList
        :return: the tuple of annotations, predictions, class lookup, image lookup
        :rtype: tuple
        """
        return prepare_mscoco_data(data, logger=self.logger())

    def _do_process(self, data):
        """
        Processes the data record(s).

        :param data: the record(s) to process
        :return: the statistic
        """
        result = None
        anns, preds, meta = self._prepare_data(data)
        if (anns is not None) and (preds is not None):
            result = self.calculate(preds, anns, meta=meta)

        return result


class TensorImageSegmentationImageStatistic(ImageSegmentationImageStatistic, abc.ABC):
    """
    Ancestor for image segmentation statistics using 4D tensors.
    """

    def _prepare_data(self, data) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """
        Processes the image pairs and returns the tuple of 4D tensor annotations, 4D tensor predictions, class lookup and image lookup.

        :param data: the image pairs to use
        :type data: ImagePairList
        :return: the tuple of annotations, predictions, class lookup, image lookup
        :rtype: tuple
        """
        return prepare_tensor_data(data, logger=self.logger())

    def _do_process(self, data):
        """
        Processes the data record(s).

        :param data: the record(s) to process
        :return: the statistic
        """
        result = None
        anns, preds, meta = self._prepare_data(data)
        if (anns is not None) and (preds is not None):
            result = self.calculate(preds, anns, meta=meta)

        return result


class TensorImageSegmentationDatasetStatistic(ImageSegmentationDatasetStatistic, abc.ABC):
    """
    Ancestor for image segmentation dataset statistics using 4D tensors.
    """

    def _prepare_data(self, data) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """
        Processes the image pairs and returns the tuple of 4D tensor annotations, 4D tensor predictions, class lookup and image lookup.

        :param data: the image pairs to use
        :type data: ImagePairList
        :return: the tuple of annotations, predictions, class lookup, image lookup
        :rtype: tuple
        """
        return prepare_tensor_data(data, logger=self.logger())

    def _do_process(self, data):
        """
        Processes the data record(s).

        :param data: the record(s) to process
        :return: the statistic
        """
        result = None
        anns, preds, meta = self._prepare_data(data)
        if (anns is not None) and (preds is not None):
            result = self.calculate(preds, anns, meta=meta)

        return result
