import os
import argparse
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModelForSequenceClassification
import pyarrow.parquet as pq

class ParquetDataset(Dataset):
    def __init__(self, parquet_dir):
        # In a real Hadoop/HDFS environment, this would read from the distributed file system.
        # Here we simulate reading from the preprocessed parquet files.
        self.table = pq.read_table(parquet_dir)
        
    def __len__(self):
        return self.table.num_rows

    def __getitem__(self, idx):
        # Extract features and label
        input_ids = self.table['input_ids'][idx].as_py()
        label = self.table['label'][idx].as_py()
        return torch.tensor(input_ids), torch.tensor(label)

def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("gloo", rank=rank, world_size=world_size) # use nccl for GPU

def cleanup():
    dist.destroy_process_group()

def train(rank, world_size, args):
    print(f"Running DDP training on rank {rank}.")
    setup(rank, world_size)

    # 1. Prepare Model
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
    model.to(rank)
    ddp_model = nn.parallel.DistributedDataParallel(model, device_ids=[rank] if torch.cuda.is_available() else None)

    # 2. Prepare Data
    dataset = ParquetDataset(args.data_path)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    # 3. Optimizer and Loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(ddp_model.parameters(), lr=args.lr)

    # 4. Training Loop
    ddp_model.train()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        total_loss = 0.0
        for batch_idx, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(rank), labels.to(rank)
            
            optimizer.zero_grad()
            outputs = ddp_model(input_ids=inputs, labels=labels)
            loss = outputs.loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0 and rank == 0:
                print(f"Epoch [{epoch}/{args.epochs}] Batch {batch_idx} Loss: {loss.item():.4f}")

    if rank == 0:
        print("Training completed. Saving model...")
        model.save_pretrained(args.output_dir)
        print(f"Model saved to {args.output_dir}")

    cleanup()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distributed PyTorch Fine-Tuning")
    parser.add_argument("--data_path", type=str, default="../preprocessing/data/processed", help="Path to processed data")
    parser.add_argument("--output_dir", type=str, default="model_output", help="Directory to save model")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased", help="Base model")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size per process")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--world_size", type=int, default=2, help="Number of participating processes")
    
    args = parser.parse_args()
    
    # In a real environment, torchrun or similar orchestrator sets rank.
    # Here we simulate local multi-processing.
    import torch.multiprocessing as mp
    mp.spawn(train,
             args=(args.world_size, args,),
             nprocs=args.world_size,
             join=True)
