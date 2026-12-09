import torch
from loss import fff_loss
from spatial_fff import SpatialFFF


def test_joint_fff_backbone_identity_gradients_and_cross_pixel_influence():
    torch.manual_seed(17)
    settings=dict(x_dim=4,y_dim=3,width=12,condition_width=6,blocks=2,
                  residual_init=True,conditional_affine=True)
    m=SpatialFFF(settings,channels=4)
    # Use an active output projection, as in the pretrained flow.
    with torch.no_grad():
        for net in [m.backbone.encoder,m.backbone.decoder]:
            net.output[-1].weight.normal_(std=.2)
    x=torch.randn(2,5,5,4)
    y=torch.randn(2,5,5,3)
    for f in ['decode','encode']:
        expected=getattr(m.backbone,f)(x.flatten(0,2),y.flatten(0,2))
        torch.testing.assert_close(getattr(m,f)(x.flatten(1),y),expected.reshape(2,-1))
    fff_loss(m,x.flatten(1),y,beta=100)['loss'].backward()
    assert all(p.grad is None for p in m.backbone.parameters())
    for adapters in (m.encoder_adapters,m.decoder_adapters):
        assert any(a.expand.weight.grad.abs().sum()>0 for a in adapters)
    with torch.no_grad():
        m.decoder_adapters[-1].expand.weight.normal_(std=.3)
    a=m.decode(x.flatten(1),y).reshape_as(x)
    x[0,0,0]+=2
    b=m.decode(x.flatten(1),y).reshape_as(x)
    assert not torch.allclose(a[0,4,4],b[0,4,4])
    torch.testing.assert_close(a[1],b[1])
