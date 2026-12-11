import json
from types import SimpleNamespace
import numpy as np
import pytest
from x2robot_dataset_v2.processors.action.master_follower import (
    MasterFollowerStreams,
    has_vr_command_stream,
)
from x2robot_utils.constants.registry import REGISTRY_ENV, clear_registry_cache


def test_vr_pose_is_unshifted_follower_and_gripper_is_master(tmp_path, monkeypatch):
    path=tmp_path/'task@MASTER_SLAVE_MODE@1';path.mkdir()
    (path/(path.name+'.json')).write_text(json.dumps({'action_topic':[
        '/teleop_controller/left_filtered_vr_cmd',
        '/teleop_controller/right_filtered_vr_cmd']}))
    clear_registry_cache()
    assert not has_vr_command_stream(str(path))
    registry=tmp_path/'domains.json'
    registry.write_text(json.dumps({'vr_command_controller':'teleop_controller'}))
    monkeypatch.setenv(REGISTRY_ENV,str(registry))
    clear_registry_cache()
    assert has_vr_command_stream(str(path))
    mapping={'left_pos':'master_left_position','right_pos':'master_right_position',
             'left_gripper':'master_left_gripper','right_gripper':'master_right_gripper'}
    cfg=dict(episode_types=['domain_x'],master_key_mapping=mapping,
        position_pairs={'left':['left_pos','left_obs'],'right':['right_pos','right_obs']},
        vr_follower_pose=True)
    router=MasterFollowerStreams(cfg,list(mapping),['left_obs','right_obs'])
    pos=np.arange(30).reshape(10,3)
    pred={'left_pos':pos,'right_pos':pos,'left_gripper':np.ones((10,1)),
          'right_gripper':np.ones((10,1))}
    ep=SimpleNamespace(path=str(path),episode_type='domain_x')
    def load(keys):
        assert set(keys)=={'left_gripper','right_gripper'}
        return {k:np.full((10,1),3.5) for k in keys},str(path/(path.name+'.json'))
    targets,meta=router.resolve(ep,pred,{},load)
    np.testing.assert_array_equal(targets['left_pos'],pos)
    assert (targets['left_gripper']==3.5).all()
    assert (pred['left_gripper']==1).all()
    assert meta['lag']==0 and meta['source']=='single_stream'
    router=MasterFollowerStreams(cfg,list(mapping),['left_obs','right_obs'])
    with pytest.raises(ValueError,match='lacks VR targets'):
        router.resolve(ep,pred,{},lambda keys: ({},None))
