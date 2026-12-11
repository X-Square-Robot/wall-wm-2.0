from pathlib import Path
import numpy as np
import yaml
from wall_x.model.vga.mot.physical_visualization import decode_physical

def test_linear200_physical_units(prepared_data_template):
    root=Path(__file__).resolve().parents[1]
    p=prepared_data_template['dataset']['processors']['action']['params']
    z=np.zeros((128,20));z[:,0]=.5;z[:,10]=-.25
    decoded=decode_physical(z,p,'domain_e')
    np.testing.assert_allclose(decoded[:,0],100)
    np.testing.assert_allclose(decoded[:,10],-50)
    np.testing.assert_allclose(decoded[:,9],.5)
    np.testing.assert_allclose(decoded[:,3:9],np.tile([1,0,0,0,1,0],(128,1)))
