#! /bin/bash

# This script prints the path of virtual environment and the base path of the project for prmopt.
echo "Virtual Environment Path: $(which python)"
path_script=$(dirname $(realpath $0))
echo "Project Base Path: $(dirname $path_script) (uv)"
