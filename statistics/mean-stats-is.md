# mean-stats-is

* accepts: idc.metrics.api.ImagePair
* generates: idc.metrics.statistic.ImageStatistic, idc.metrics.statistic.ImageStatisticList

Calculates the specified mean statistics for image segmentation data. Uses 1.0 for the score. Based on: https://gist.github.com/ilmonteux/8340df952722f3a1030a7d937e701b5a

```
usage: mean-stats-is [-h] [-l {DEBUG,INFO,WARNING,ERROR,CRITICAL}]
                     [-N LOGGER_NAME] [--skip] -s {iou,dice} [{iou,dice} ...]
                     [-t {standard,soft,naive}] [-c]

Calculates the specified mean statistics for image segmentation data. Uses 1.0
for the score. Based on:
https://gist.github.com/ilmonteux/8340df952722f3a1030a7d937e701b5a

options:
  -h, --help            show this help message and exit
  -l {DEBUG,INFO,WARNING,ERROR,CRITICAL}, --logging_level {DEBUG,INFO,WARNING,ERROR,CRITICAL}
                        The logging level to use. (default: WARN)
  -N LOGGER_NAME, --logger_name LOGGER_NAME
                        The custom name to use for the logger, uses the plugin
                        name by default (default: None)
  --skip                Disables the plugin, removing it from the pipeline.
                        (default: False)
  -s {iou,dice} [{iou,dice} ...], --statistic {iou,dice} [{iou,dice} ...]
                        The statistic(s) to compute. (default: None)
  -t {standard,soft,naive}, --metric_type {standard,soft,naive}
                        The type of metric to use. (default: standard)
  -c, --mean_per_class  Whether to calculate the mean per class. (default:
                        False)
```
