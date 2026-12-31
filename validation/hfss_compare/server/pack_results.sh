#!/bin/bash
cd "$(dirname "$0")"
tar czf shapespro_hfss_results.tar.gz logs $(find validation/hfss_compare/runs -name 'shapespro_*_fine.*')
ls -lh shapespro_hfss_results.tar.gz
