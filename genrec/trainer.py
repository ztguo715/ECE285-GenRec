"""
定义训练 loop，包括：
    optimizer、scheduler；
    每轮 epoch 运行；
    loss 记录；
是你想微调 TIGER 或调参数的地方。
"""

import os
from tqdm import tqdm  # 显示训练进度条
import numpy as np
from collections import defaultdict, OrderedDict  # 用于按顺序组织验证指标
from logging import getLogger
import torch
from torch.optim import AdamW  # Transformer 默认优化器
from torch.nn.utils import clip_grad_norm_  # 限制梯度范数，防止爆炸
from transformers.optimization import get_scheduler   # 设置学习率调度器（如 cosine）
from accelerate import Accelerator  # HuggingFace Accelerate 库，用于多 GPU 或 CPU 分布式训练；

from genrec.model import AbstractModel
from genrec.tokenizer import AbstractTokenizer  # AbstractModel、AbstractTokenizer：TIGER 继承自这些抽象类
from genrec.evaluator import Evaluator  # 计算推荐指标（如 Recall@K）
from genrec.utils import get_file_name, get_total_steps, config_for_log, log  # 用于日志和模型文件路径管理




# Trainer 类定义与初始化
class Trainer:
    """
    A class that handles the training process for a model.

    Args:
        config (dict): The configuration parameters for training.
        model (AbstractModel): The model to be trained.
        tokenizer (AbstractTokenizer): The tokenizer used for tokenizing the data.

    Attributes:
        config (dict): The configuration parameters for training.
        model (AbstractModel): The model to be trained.
        evaluator (Evaluator): The evaluator used for evaluating the model.
        logger (Logger): The logger used for logging training progress.
        project_dir (str): The directory path for saving tensorboard logs.
        accelerator (Accelerator): The accelerator used for distributed training
        saved_model_ckpt (str): The file path for saving the trained model checkpoint.

    Methods:
        fit(train_dataloader, val_dataloader): Trains the model using the provided training and validation dataloaders.
        evaluate(dataloader, split='test'): Evaluate the model on the given dataloader.
        end(): Ends the training process and releases any used resources.
    """

    def __init__(self, config: dict, model: AbstractModel, tokenizer: AbstractTokenizer):
        self.config = config  # 配置文件中的参数字典
        self.model = model
        self.accelerator = config['accelerator']  # 用于加速和 DDP 支持
        self.evaluator = Evaluator(config, tokenizer)
        self.logger = getLogger()  # 记录训练日志

        self.saved_model_ckpt = os.path.join(   # 定义模型保存路径 saved_model_ckpt，并确保目录存在。
            self.config['ckpt_dir'],
            get_file_name(self.config, suffix='.pth')
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)

    # 主训练方法：fit（）
    def fit(self, train_dataloader, val_dataloader):  # 接收训练和验证两个数据加载器
        """
        Trains the model using the provided training and validation dataloaders.

        Args:
            train_dataloader: The dataloader for training data.
            val_dataloader: The dataloader for validation data.
        """
        # 定义优化器 & 学习率调度器
        '''修改开始'''
        # optimizer = AdamW(  # 使用 AdamW 优化器，根据配置设定 lr 和 weight_decay
        #     self.model.parameters(),
        #     lr=self.config['lr'],
        #     weight_decay=self.config['weight_decay']
        # )

        # <<< 核心修改：使用 AdamW_RMSNorm 而不是 AdamW 或 Adafactor
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']  # weight_decay 在内部处理
        )
        '''修改结束'''

        total_n_steps = get_total_steps(self.config, train_dataloader)
        if total_n_steps == 0:  # 当数据为空时，直接退出。
            self.log('No training steps needed.')
            return

        # 使用 HuggingFace 的 cosine 学习率调度器，有 warmup 步数。
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=self.config['warmup_steps'],
            num_training_steps=total_n_steps,
        )

        # 使用 accelerator 准备训练
        # 使用 accelerator.prepare() 将模型与相关对象迁移至设备（如 GPU 或 CPU），并包装以支持多进程训练。
        self.model, optimizer, train_dataloader, val_dataloader, scheduler = self.accelerator.prepare(
            self.model, optimizer, train_dataloader, val_dataloader, scheduler
        )
        # 启用 tensorboard 记录训练过程（用于可视化）。
        self.accelerator.init_trackers(
            project_name=get_file_name(self.config, suffix=''),
            config=config_for_log(self.config),
            init_kwargs={"tensorboard": {"flush_secs": 60}},
        )

        # Epoch 循环
        # 根据总步数估算训练轮数
        n_epochs = np.ceil(total_n_steps / (len(train_dataloader) * self.accelerator.num_processes)).astype(int)
        best_epoch = 0
        best_val_score = -1  # 记录验证集上表现最好的模型信息。
        '''新增 初始化全局步数计数器'''
        global_step = 0


        # 记录验证集上表现最好的模型信息
        for epoch in range(n_epochs):
            # Training
            self.model.train()  # 设置模型为训练模式
            total_loss = 0.0
            train_progress_bar = tqdm(  # 创建带进度条的数据加载器
                train_dataloader,
                total=len(train_dataloader),
                desc=f"Training - [Epoch {epoch + 1}]",
            )
            # 标准 PyTorch 训练流程，前向传播得到 loss，然后用 accelerator.backward() 做反向传播（兼容 DDP）。
            for batch in train_progress_bar:
                optimizer.zero_grad()
                outputs = self.model(batch)
                loss = outputs.loss
                self.accelerator.backward(loss)
                # 梯度裁剪，防止爆炸
                if self.config['max_grad_norm'] is not None:
                    '''新增开始'''
                    # 手动计算总范数以用于日志记录，这会遍历一遍所有梯度，有一定的开销，但对于调试非常有用
                    # 在 DDP 中，需要先同步梯度，但 accelerator.clip_grad_norm_ 内部会处理
                    # 为了简化日志，我们可以在主进程上计算未裁剪的范数
                    # 如果 unclipped_norm 几乎每一步都超过 max_grad_norm，说明虽然梯度裁剪保护了它不崩溃，但基础学习率设置得过高，或者模型初始化有问题。应该考虑适当降低 config['lr']。
                    if self.accelerator.is_main_process:
                        unclipped_norm = torch.norm(torch.stack(
                            [torch.norm(p.grad.detach()) for p in self.model.parameters() if p.grad is not None]))
                        self.accelerator.log({"Gradient/unclipped_norm": unclipped_norm.item()}, step=global_step)  # 你的全局步数
                    '''新增结束'''

                    clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])
                # 更新参数、调整学习率。
                optimizer.step()
                scheduler.step()
                '''新增 每次参数更新后，递增全局步数计数器'''
                global_step += 1

                # 累计训练损失
                total_loss = total_loss + loss.item()

            # 记录 tensorboard 日志和本地日志
            self.accelerator.log({"Loss/train_loss": total_loss / len(train_dataloader)}, step=epoch + 1)
            self.log(f'[Epoch {epoch + 1}] Train Loss: {total_loss / len(train_dataloader)}')

            # 每 eval_interval 轮进行一次验证
            if (epoch + 1) % self.config['eval_interval'] == 0:
                all_results = self.evaluate(val_dataloader, split='val')  # 使用验证集评估模型
                if self.accelerator.is_main_process:
                    for key in all_results:
                        self.accelerator.log({f"Val_Metric/{key}": all_results[key]}, step=epoch + 1)
                    self.log(f'[Epoch {epoch + 1}] Val Results: {all_results}')
                val_score = all_results[self.config['val_metric']]
                # 如果当前验证分数优于最优值，则保存模型
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_epoch = epoch + 1
                    if self.accelerator.is_main_process:
                        if self.config['use_ddp']: # unwrap model for saving
                            unwrapped_model = self.accelerator.unwrap_model(self.model)
                            torch.save(unwrapped_model.state_dict(), self.saved_model_ckpt)
                        else:
                            torch.save(self.model.state_dict(), self.saved_model_ckpt)
                        self.log(f'[Epoch {epoch + 1}] Saved model checkpoint to {self.saved_model_ckpt}')
                # 满足 early stopping 条件时提前终止
                if self.config['patience'] is not None and epoch + 1 - best_epoch >= self.config['patience']:
                    self.log(f'Early stopping at epoch {epoch + 1}')
                    break
        self.log(f'Best epoch: {best_epoch}, Best val score: {best_val_score}')

    # 模型评估
    def evaluate(self, dataloader, split='test'):
        """
        Evaluate the model on the given dataloader.

        Args:
            dataloader (torch.utils.data.DataLoader): The dataloader to evaluate on.
            split (str, optional): The split name. Defaults to 'test'.

        Returns:
            OrderedDict: A dictionary containing the evaluation results.
        """
        self.model.eval()

        all_results = defaultdict(list)
        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"Eval - {split}",
        )

        """【confidence 修改 8.4】"""
        # 确保 Trainer 能正确地将 model.generate 返回的复杂字典传递给 Evaluator
        for batch in val_progress_bar:
            with torch.no_grad():
                batch = {k: v.to(self.accelerator.device) for k, v in batch.items()}
                # generate_output 可能是 dict（含 'preds'+'eval_data'）或原始 tensor
                if self.config['use_ddp']:
                    generate_output = self.model.module.generate(batch, n_return_sequences=self.evaluator.maxk)
                else:
                    generate_output = self.model.generate(batch, n_return_sequences=self.evaluator.maxk)

                # 兼容两种返回格式
                if isinstance(generate_output, dict):
                    preds = generate_output['preds']
                    eval_data = generate_output.get('eval_data', None)
                else:
                    preds = generate_output
                    eval_data = None

                if self.config['use_ddp']:
                    all_preds, all_labels = self.accelerator.gather_for_metrics(
                        (preds, batch['labels']))
                    if eval_data is not None:
                        results = self.evaluator.calculate_metrics(all_preds, all_labels, eval_data)
                    else:
                        results = self.evaluator.calculate_metrics(all_preds, all_labels)
                else:
                    if eval_data is not None:
                        results = self.evaluator.calculate_metrics(
                            preds=preds, labels=batch['labels'], eval_data=eval_data)
                    else:
                        results = self.evaluator.calculate_metrics(preds, batch['labels'])

                for key, value in results.items():
                    all_results[key].append(value)
        """ 新增结束 """

        # for batch in val_progress_bar:
        #     with torch.no_grad():
        #         batch = {k: v.to(self.accelerator.device) for k, v in batch.items()}
        #         if self.config['use_ddp']: # ddp, gather data from all devices for evaluation
        #             preds = self.model.module.generate(batch, n_return_sequences=self.evaluator.maxk)
        #             all_preds, all_labels = self.accelerator.gather_for_metrics((preds, batch['labels']))
        #             results = self.evaluator.calculate_metrics(all_preds, all_labels)
        #         else:
        #             preds = self.model.generate(batch, n_return_sequences=self.evaluator.maxk)
        #             results = self.evaluator.calculate_metrics(preds, batch['labels'])
        #
        #         for key, value in results.items():
        #             all_results[key].append(value)

        output_results = OrderedDict()
        """【confidence 修改 8.4】"""
        # 直接遍历 all_results 的所有键，这样不会漏掉任何一个计算出的指标
        for key in sorted(all_results.keys()):  # 使用 sorted() 让输出结果有序
            if all_results[key]:  # 确保列表不为空
                output_results[key] = torch.cat(all_results[key]).mean().item()
        return output_results
        """ 替换结束 """

        # for metric in self.config['metrics']:
        #     for k in self.config['topk']:
        #         key = f"{metric}@{k}"
        #         output_results[key] = torch.cat(all_results[key]).mean().item()
        # return output_results

    def end(self):
        """
        Ends the training process and releases any used resources
        """
        self.accelerator.end_training()

    def log(self, message, level='info'):
        return log(message, self.config['accelerator'], self.logger, level=level)