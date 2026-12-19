from setuptools import find_packages,setup
from typing import List

hypen_e_dot='-e .'
def get_requirements(file_path:str)->List[str]:
    '''
    this function eill return the list of requiremetns'''
    requirements=[]
    with open(file_path) as file_obj:
        requiremetns=file_obj.readlines()
        [req.replace("\n","") for req in requirements]

        if hypen_e_dot in requiremetns:
            requiremetns.remove(hypen_e_dot)
        return requiremetns    
setup(
    name='MLproject',
    version='0.0.1',
    author='kheta Ram',
    author_email='kheteshchoudh@gmail.com',
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt')

)