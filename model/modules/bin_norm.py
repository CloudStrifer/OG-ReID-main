import copy
import torch
from torch import nn
import torch.nn.functional as F
import torch.autograd as autograd
from torch.autograd import Variable
from torch.nn.parameter import Parameter


class Meta_bn_norm(nn.BatchNorm2d):
    def __init__(
        self,
        num_features,
        norm_opt: dict = None,
        eps=1e-05,
        momentum=0.1,
        weight_freeze=False,
        bias_freeze=False,
        weight_init=1.0,
        bias_init=0.0,
    ):

        if not weight_freeze:
            weight_freeze = norm_opt["BN_W_FREEZE"]
        if not bias_freeze:
            bias_freeze = norm_opt["BN_B_FREEZE"]

        affine = True if norm_opt["BN_AFFINE"] else False
        track_running_stats = True if norm_opt["BN_RUNNING"] else False
        super().__init__(num_features, eps, momentum, affine, track_running_stats)

        if weight_init is not None:
            self.weight.data.fill_(weight_init)
        if bias_init is not None:
            self.bias.data.fill_(bias_init)
        self.weight.requires_grad_(not weight_freeze)
        self.bias.requires_grad_(not bias_freeze)

    def forward(self, inputs, opt: dict = None):
        if inputs.dim() != 4:
            raise ValueError("expected 4D input (got {}D input)".format(inputs.dim()))
        if opt != None:
            use_meta_learning = False
            if opt["param_update"]:
                if self.weight is not None:
                    if self.compute_meta_params:
                        use_meta_learning = True
        else:
            use_meta_learning = False

        if self.training:
            norm_type = opt["type_running_stats"]
        else:
            norm_type = "eval"

        if use_meta_learning and self.affine:
            updated_weight = update_parameter(self.weight, self.w_step_size, opt)
            updated_bias = update_parameter(self.bias, self.b_step_size, opt)
        else:
            updated_weight = self.weight
            updated_bias = self.bias

        if opt == None:
            compute_each_batch = False
        else:
            try:
                if opt["each_domain"]:
                    compute_each_batch = True
                else:
                    compute_each_batch = False
            except:  # if opt['each_domain'] does not exist
                compute_each_batch = False
        if norm_type == "eval":
            compute_each_batch = False

        if compute_each_batch:
            domain_idx = opt["domains"]
            unique_domain_idx = [int(x) for x in torch.unique(domain_idx).cpu()]
            cnt = 0
            for j in unique_domain_idx:
                t_logical_domain = domain_idx == j

                if norm_type == "general":  # update, but not apply running_mean/var
                    result_local = F.batch_norm(
                        inputs[t_logical_domain],
                        self.running_mean,
                        self.running_var,
                        updated_weight,
                        updated_bias,
                        self.training,
                        self.momentum,
                        self.eps,
                    )
                elif norm_type == "hold":  # not update, not apply running_mean/var
                    result_local = F.batch_norm(
                        inputs[t_logical_domain],
                        None,
                        None,
                        updated_weight,
                        updated_bias,
                        self.training,
                        self.momentum,
                        self.eps,
                    )
                elif norm_type == "eval":  # fix and apply running_mean/var,
                    if self.running_mean is None:
                        result_local = F.batch_norm(
                            inputs[t_logical_domain],
                            None,
                            None,
                            updated_weight,
                            updated_bias,
                            True,
                            self.momentum,
                            self.eps,
                        )
                    else:
                        result_local = F.batch_norm(
                            inputs[t_logical_domain],
                            self.running_mean,
                            self.running_var,
                            updated_weight,
                            updated_bias,
                            False,
                            self.momentum,
                            self.eps,
                        )

                if cnt == 0:
                    result = copy.copy(result_local)
                else:
                    result = torch.cat((result, result_local), 0)
                cnt += 1

        else:
            if norm_type == "general":  # update, but not apply running_mean/var
                result = F.batch_norm(
                    inputs,
                    self.running_mean,
                    self.running_var,
                    updated_weight,
                    updated_bias,
                    self.training,
                    self.momentum,
                    self.eps,
                )
            elif norm_type == "hold":  # not update, not apply running_mean/var
                result = F.batch_norm(
                    inputs,
                    None,
                    None,
                    updated_weight,
                    updated_bias,
                    self.training,
                    self.momentum,
                    self.eps,
                )
            elif norm_type == "eval":  # fix and apply running_mean/var,
                if self.running_mean is None:
                    result = F.batch_norm(
                        inputs,
                        None,
                        None,
                        updated_weight,
                        updated_bias,
                        True,
                        self.momentum,
                        self.eps,
                    )
                else:
                    result = F.batch_norm(
                        inputs,
                        self.running_mean,
                        self.running_var,
                        updated_weight,
                        updated_bias,
                        False,
                        self.momentum,
                        self.eps,
                    )

        return result


class Meta_in_norm(nn.InstanceNorm2d):
    def __init__(
        self,
        num_features,
        norm_opt: dict = None,
        eps=1e-05,
        momentum=0.1,
        weight_freeze=False,
        bias_freeze=False,
        weight_init=1.0,
        bias_init=0.0,
    ):

        if not weight_freeze:
            weight_freeze = norm_opt["IN_W_FREEZE"]
        if not bias_freeze:
            bias_freeze = norm_opt["IN_B_FREEZE"]

        affine = True if norm_opt["IN_AFFINE"] else False
        track_running_stats = True if norm_opt["IN_RUNNING"] else False
        super().__init__(num_features, eps, momentum, affine, track_running_stats)

        if self.weight is not None:
            if weight_init is not None:
                self.weight.data.fill_(weight_init)
            self.weight.requires_grad_(not weight_freeze)
        if self.bias is not None:
            if bias_init is not None:
                self.bias.data.fill_(bias_init)
            self.bias.requires_grad_(not bias_freeze)
        self.in_fc_multiply = norm_opt["IN_FC_MULTIPLY"]

    def forward(self, inputs, opt: dict = None):
        if inputs.dim() != 4:
            raise ValueError("expected 4D input (got {}D input)".format(inputs.dim()))

        if (inputs.shape[2] == 1) and (inputs.shape[2] == 1):  # fc layers
            inputs[:] *= self.in_fc_multiply
            return inputs
        else:
            if opt != None:
                use_meta_learning = False
                if opt["param_update"]:
                    if self.weight is not None:
                        if self.compute_meta_params:
                            use_meta_learning = True
            else:
                use_meta_learning = False

            if self.training:
                norm_type = opt["type_running_stats"]
            else:
                norm_type = "eval"

            if use_meta_learning and self.affine:
                updated_weight = update_parameter(self.weight, self.w_step_size, opt)
                updated_bias = update_parameter(self.bias, self.b_step_size, opt)
            else:
                updated_weight = self.weight
                updated_bias = self.bias

            if norm_type == "general":
                return F.instance_norm(
                    inputs,
                    self.running_mean,
                    self.running_var,
                    updated_weight,
                    updated_bias,
                    self.training,
                    self.momentum,
                    self.eps,
                )
            elif norm_type == "hold":
                return F.instance_norm(
                    inputs,
                    None,
                    None,
                    updated_weight,
                    updated_bias,
                    self.training,
                    self.momentum,
                    self.eps,
                )
            elif norm_type == "eval":
                if self.running_mean is None:
                    return F.instance_norm(
                        inputs,
                        None,
                        None,
                        updated_weight,
                        updated_bias,
                        True,
                        self.momentum,
                        self.eps,
                    )
                else:
                    return F.instance_norm(
                        inputs,
                        self.running_mean,
                        self.running_var,
                        updated_weight,
                        updated_bias,
                        False,
                        self.momentum,
                        self.eps,
                    )


class Meta_bin_gate_ver2(nn.Module):
    def __init__(self, num_features, norm_opt: dict = None, **kwargs):
        super().__init__()

        self.bat_n = Meta_bn_norm(num_features, norm_opt, **kwargs)
        self.ins_n = Meta_in_norm(num_features, norm_opt, **kwargs)

        self.gate = Parameter(torch.Tensor(num_features))
        if norm_opt["BIN_INIT"] == "one":
            self.gate.data.fill_(1.0)
        elif norm_opt["BIN_INIT"] == "zero":
            self.gate.data.fill_(0.0)
        elif norm_opt["BIN_INIT"] == "half":
            self.gate.data.fill_(0.5)
        elif norm_opt["BIN_INIT"] == "random":
            self.gate.data = torch.rand(num_features)
        setattr(self.gate, "bin_gate", True)

    def forward(self, inputs, opt: dict = None):

        if inputs.dim() != 4:
            raise ValueError("expected 4D input (got {}D input)".format(inputs.dim()))

        if opt != None:
            use_meta_learning_gates = False
            if opt["param_update"]:
                if self.compute_meta_gates:
                    use_meta_learning_gates = True
        else:
            use_meta_learning_gates = False

        if use_meta_learning_gates:
            update_gate = update_parameter(self.gate, self.g_step_size, opt)
            if opt["inner_clamp"]:
                update_gate.data.clamp_(min=0, max=1)
        else:
            update_gate = self.gate

        out1 = self.bat_n(inputs, opt)
        out2 = self.ins_n(inputs, opt)

        out = out1.mul_(update_gate[None, :, None, None]) + out2.mul_(
            (1 - update_gate[None, :, None, None])
        )

        return out


def update_parameter(param, step_size, opt: dict = None):
    loss = opt["meta_loss"]
    use_second_order = opt["use_second_order"]
    allow_unused = opt["allow_unused"]
    stop_gradient = opt["stop_gradient"]
    flag_update = False
    if step_size is not None:
        if not stop_gradient:
            if param is not None:
                if opt["auto_grad_outside"]:
                    if opt["grad_params"][0] == None:
                        del opt["grad_params"][0]
                        updated_param = param
                    else:
                        updated_param = param - step_size * opt["grad_params"][0]
                        del opt["grad_params"][0]
                else:
                    grad = autograd.grad(
                        loss,
                        param,
                        create_graph=use_second_order,
                        allow_unused=allow_unused,
                    )[0]
                    updated_param = param - step_size * grad
                flag_update = True
        else:
            if param is not None:

                if opt["auto_grad_outside"]:
                    if opt["grad_params"][0] == None:
                        del opt["grad_params"][0]
                        updated_param = param
                    else:
                        updated_param = param - step_size * opt["grad_params"][0]
                        del opt["grad_params"][0]
                else:
                    grad = Variable(
                        autograd.grad(
                            loss,
                            param,
                            create_graph=use_second_order,
                            allow_unused=allow_unused,
                        )[0].data,
                        requires_grad=False,
                    )
                    updated_param = param - step_size * grad
                flag_update = True
    if not flag_update:
        return param

    return updated_param
