import torch
from compare_spatial_adapters import make, ring_features
from model import ConditionalFreeFormFlow


def test_frozen_9x9_arms_and_crop_halo():
    torch.manual_seed(73)
    settings=dict(x_dim=4,y_dim=3,width=12,condition_width=8,blocks=2,residual_init=True,
                  conditional_affine=True,sky_context=True,multiscale_sky=True)
    parent=ConditionalFreeFormFlow(**settings)
    with torch.no_grad():
        parent.decoder.output[-1].weight.normal_(std=.2)
    state=dict(model_settings=settings,model_state_dict=parent.state_dict())
    raw=torch.randn(64,64,3)
    z=torch.randn(1,5,5,4)
    packed=ring_features(raw,parent,2,3,5)
    full=ring_features(raw,parent)
    torch.testing.assert_close(full[2:7,3:8],packed)
    for r,c in [(0,0),(3,4),(63,60)]:
        patch=raw[r,c].expand(9,9,-1).clone()
        for i in range(9):
            for j in range(9):
                if 0<=r+i-4<64 and 0<=c+j-4<64:
                    patch[i,j]=raw[r+i-4,c+j-4]
        torch.testing.assert_close(full[r,c],parent.pack_sky_patch(patch))
    for arm in ('A','B'):
        model=make(state,arm)
        y=packed.unsqueeze(0)
        torch.testing.assert_close(model.decode(z.flatten(1),y),parent.decode(z,y).flatten(1))
        assert not any(p.requires_grad for p in model.backbone.parameters())
        with torch.no_grad():
            model.decoder_adapters[-1].expand.weight.normal_(std=.2)
        z2=z.clone()
        z2[:,0,0]+=1
        delta=(model.decode(z2.flatten(1),y)-model.decode(z.flatten(1),y)).reshape_as(z)
        if arm=='A':
            assert delta[:,4,4].abs().max()==0
        else:
            assert delta[:,4,4].abs().max()>0
