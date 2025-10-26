import numpy as np
import torch
import torch.utils.data
from utils import read_csv
from transformers import BertModel, BertTokenizer


def seq2kmer_bert(seq, k):
    """
    Convert original sequence to kmers

    Arguments:
    seq -- str, original sequence.
    k -- int, kmer of length k specified.

    Returns:
    kmers -- str, kmers separated by space

    """
    seq_length = len(seq)
    kmer = [seq[x:x + k] for x in range(seq_length - k + 1)]
    kmers = " ".join(kmer)
    return kmers


def DNA_Bert(dataloader, BERT_model_path, device):
    features = []
    seq = []

    # BERT Embedding
    bert_model_path = BERT_model_path  # TODO: fine-tuning
    tokenizer = BertTokenizer.from_pretrained(bert_model_path, do_lower_case=False)
    model = BertModel.from_pretrained(bert_model_path)
    model = model.to(device)
    model = model.eval()

    for sequences in dataloader:
        seq.append(sequences)

        ids = tokenizer.batch_encode_plus(sequences, add_special_tokens=True)
        input_ids = torch.tensor(ids['input_ids']).to(device)
        token_type_ids = torch.tensor(ids['token_type_ids']).to(device)
        attention_mask = torch.tensor(ids['attention_mask']).to(device)
        with torch.no_grad():
            embedding = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)[0]
            # print(embedding.shape)
        embedding = embedding.cpu().numpy()
        for seq_num in embedding:
            features.append(seq_num)  # (512, 768)  因为BERT设定最长512.

    return features


def DNABert(data_path, BERT_model_path, device, k):
    sequences1, label = read_csv(data_path)
    sequences = []
    Bert_Feature = []
    for seq in sequences1:
        seq = seq.strip()
        ss = seq2kmer_bert(seq, k)
        sequences.append(ss)
    dataloader = torch.utils.data.DataLoader(sequences, batch_size=256, shuffle=False)
    Features = DNA_Bert(dataloader, BERT_model_path, device)
    for i in Features:
        Feature = np.array(i)
        Bert_Feature.append(Feature)
    bb = np.array(Bert_Feature)
    data = bb
    return data, label
