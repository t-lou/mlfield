Create a script main.py that counts the words of a text file given as the first argument and prints the
three most frequent words, one per line as "word count". Words are compared case-insensitively.
If the file does not exist, print a warning and exit with code 1.

Put the counting into a function top_words(text, n) in wordcount.py. It returns a list of (word, count)
pairs, the most frequent first; equal counts are ordered alphabetically.

Examples:
top_words("b a b c a b", 2) -> [("b", 3), ("a", 2)]
top_words("", 3) -> []
