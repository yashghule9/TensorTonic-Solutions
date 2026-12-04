class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        special_tokens = [
            self.pad_token,
            self.unk_token,
            self.bos_token,
            self.eos_token
         ]

        for idx, token in enumerate(special_tokens):
            self.word_to_id[token] = idx
            self.id_to_word[idx] = token


        lowercase_texts = [text.lower() for text in texts]
        tokenized_texts = [sentence.split() for sentence in lowercase_texts]
        unique_words = set()
        for sentence in tokenized_texts:
            
            for word in sentence:
                
                unique_words.add(word)

        sorted_words = sorted(unique_words)

        
        for idx, word in enumerate(sorted_words, start=4):
            
            self.word_to_id[word] = idx
            self.id_to_word[idx] = word
            
        self.vocab_size = len(self.word_to_id)

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        text = text.lower()
        tokens = text.split()
        token_ids = []
        for word in tokens:
            token_id = self.word_to_id.get(word, 1)
            token_ids.append(token_id)

        return token_ids
    

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        words = []

        for token_id in ids:
            word = self.id_to_word.get(token_id, "<UNK>")
            words.append(word)
    
        return " ".join(words)