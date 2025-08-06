import os
import torch
from tqdm import tqdm
from utils.utils import get_lr

import os
import torch
from tqdm import tqdm
from utils.utils import get_lr


def fit_one_epoch(model_train, model, focal_loss, loss_history, eval_callback, optimizer, epoch,
                  epoch_step, epoch_step_val, gen, gen_val, Epoch, cuda, fp16, scaler, save_period, save_dir,
                  local_rank=0):
    loss = 0
    val_loss = 0

    if local_rank == 0:
        print('开始训练')
        pbar = tqdm(total=epoch_step, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)
    model_train.train()
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step:
            break
        images, targets = batch[0], batch[1]
        with torch.no_grad():
            if cuda:
                images = images.cuda(local_rank)
                targets = [ann.cuda(local_rank) for ann in targets]
        # ----------------------#
        #   清零梯度
        # ----------------------#
        optimizer.zero_grad()
        if not fp16:
            # -------------------#
            #   获得预测结果
            # -------------------#
            _, regression, classification, anchors = model_train(images)
            # -------------------#
            #   计算损失
            # -------------------#
            loss_value, _, _ = focal_loss(classification, regression, anchors, targets, cuda=cuda)

            loss_value.backward()
            torch.nn.utils.clip_grad_norm_(model_train.parameters(), 1e-1)
            optimizer.step()
        else:
            from torch.cuda.amp import autocast
            with autocast():
                # -------------------#
                #   获得预测结果
                # -------------------#
                _, regression, classification, anchors = model_train(images)
                # -------------------#
                #   计算损失
                # -------------------#
                loss_value, _, _ = focal_loss(classification, regression, anchors, targets, cuda=cuda)

            # ----------------------#
            #   反向传播
            # ----------------------#
            scaler.scale(loss_value).backward()
            scaler.step(optimizer)
            scaler.update()

        loss += loss_value.item()

        if local_rank == 0:
            pbar.set_postfix(**{'loss': loss / (iteration + 1), 'lr': get_lr(optimizer)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('完成训练')
        print('开始验证')
        pbar = tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{Epoch} 验证', postfix=dict, mininterval=0.3)

    model_train.eval()
    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        images, targets = batch[0], batch[1]
        with torch.no_grad():
            if cuda:
                images = images.cuda(local_rank)
                targets = [ann.cuda(local_rank) for ann in targets]
            # ----------------------#
            #   清零梯度
            # ----------------------#
            optimizer.zero_grad()
            # -------------------#
            #   获得预测结果
            # -------------------#
            _, regression, classification, anchors = model_train(images)
            # -------------------#
            #   计算损失
            # -------------------#
            loss_value, _, _ = focal_loss(classification, regression, anchors, targets, cuda=cuda)

        val_loss += loss_value.item()
        if local_rank == 0:
            pbar.set_postfix(**{'val_loss': val_loss / (iteration + 1)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('完成验证')

        # 调用 eval_callback 获取评估指标
        if eval_callback is not None:
            eval_callback.on_epoch_end(epoch + 1, model_train)
            # 获取最新的评估指标
            metrics = eval_callback.metrics
            precision = metrics["Precision"][-1]
            recall = metrics["Recall"][-1]
            map50 = metrics["mAP@50"][-1]
            map5095 = metrics["mAP@50:95"][-1]
        else:
            precision = 0.0
            recall = 0.0
            map50 = 0.0
            map5095 = 0.0

        # 记录损失和评估指标
        loss_history.append_loss(epoch + 1, loss / epoch_step, val_loss / epoch_step_val,
                                 precision=precision, recall=recall, map50=map50, map5095=map5095)

        print('Epoch: ' + str(epoch + 1) + '/' + str(Epoch))
        print('总损失: %.3f || 验证损失: %.3f ' % (loss / epoch_step, val_loss / epoch_step_val))
        print('精确率: %.3f || 召回率: %.3f || mAP@50: %.3f || mAP@50:95: %.3f' % (precision, recall, map50, map5095))

        # -----------------------------------------------#
        #   保存权值
        # -----------------------------------------------#
        if (epoch + 1) % save_period == 0 or epoch + 1 == Epoch:
            torch.save(model.state_dict(), os.path.join(save_dir, 'ep%03d-loss%.3f-val_loss%.3f-map50%.3f.pth' %
                                                        (epoch + 1, loss / epoch_step, val_loss / epoch_step_val,
                                                         map50)))

        if len(eval_callback.metrics["mAP@50"]) <= 1 or (map50 >= max(eval_callback.metrics["mAP@50"])):
            print('基于 mAP@50 保存最佳模型到 best_epoch_weights.pth')
            torch.save(model.state_dict(), os.path.join(save_dir, "best_epoch_weights.pth"))

        torch.save(model.state_dict(), os.path.join(save_dir, "last_epoch_weights.pth"))