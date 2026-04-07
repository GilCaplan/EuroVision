import numpy as np, time, datetime, scipy.io, os, pdb, pickle
from scipy.sparse import csr_matrix
import PIL.Image
from utils import get_pts_in_box, draw_bbox, vis_results, get_A_matrix_from_geom, get_query_data, get_shortlist_data

def create_db(image_visual_words, num_visual_words, idf):
    """
    create the image database with an inverted file represented as a sparse matrix.
    the sparse matrix has dimension number_of_visual_words x number_of_images
    the stored representation should be l2 normalized

    image_visual_words: list of arrays indicating the visual words present in each image
    num_visual_words: total number of visual words in the visual codebook
    idf: array with idf weights per visual word
    return ->
    db: sparse matrix representing the inverted file
    """

    # create DB here - your code
    N = len(image_visual_words)
    rows, cols, vals = [], [], []
    for j, vw in enumerate(image_visual_words):
        unique_words, counts = np.unique(vw, return_counts=True)
        for w, c in zip(unique_words, counts):
            if w < num_visual_words:
                rows.append(w)
                cols.append(j)
                vals.append(float(c) * idf[w])

    db = csr_matrix((vals, (rows, cols)), shape=(num_visual_words, N), dtype=np.float32)

    # L2-normalise each column
    col_norms = np.sqrt(np.array(db.multiply(db).sum(axis=0))).flatten()
    col_norms[col_norms == 0] = 1.0
    db = db.multiply(1.0 / col_norms)

    return db


def get_idf(image_visual_words, num_visual_words):
    """
    Calculate the IDF weight for visual word

    image_visual_words: list of arrays indicating the visual words present in each image
    num_visual_words: total number of visual words in the visual codebook
    return -> 
    idf: array with idf weights per visual word
    """

    # calculate idf here - your code
    N = len(image_visual_words)
    n = np.zeros(num_visual_words, dtype=np.float64)
    for vw in image_visual_words:
        unique_words = np.unique(vw)
        valid = unique_words[unique_words < num_visual_words]
        n[valid] += 1.0

    idf = np.zeros(num_visual_words, dtype=np.float64)
    mask = n > 0
    idf[mask] = np.log(N / n[mask])

    return idf



def retrieve(db, query_visual_words, idf):
    """
    Search the database with a query, sort images base on similarity to the query. 
    Returns ranked list of image ids and the corresponding similarities

    db: image database
    query_visual_words: array with visual words of the query image
    idf: idf weights
    return -> 
    ranking: sorted list of image ids based on similarities to the query
    sim: sorted list of similarities
    """

    # search here - your code
    num_visual_words = db.shape[0]
    q_words, q_counts = np.unique(query_visual_words, return_counts=True)
    q_vec = np.zeros(num_visual_words, dtype=np.float64)
    for w, c in zip(q_words, q_counts):
        if w < num_visual_words:
            q_vec[w] = float(c) * idf[w]

    norm = np.linalg.norm(q_vec)
    if norm > 0:
        q_vec /= norm

    # Cosine similarity: db columns are already L2-normalised
    scores = np.array(db.T.dot(q_vec)).flatten()
    ranking = np.argsort(-scores)
    sim = scores[ranking]

    return ranking, sim


def get_tentative_correspondences(query_visual_words, shortlist_visual_words):
    """
    query_visual_words: 1D array with visual words of the query
    shortlist_visual_words: list of 1D arrays with visual words of top-ranked images
    return ->
    correspondences: list of lists of correspondences
    """

    correspondences = []

    for i in range(len(shortlist_visual_words)):  # loop over the provided list of DB images

        corr = []

        #### append correspondences for image i - your code
        db_vw = shortlist_visual_words[i]
        # Build lookup: visual word -> list of db feature indices
        word_to_db = {}
        for d_idx, w in enumerate(db_vw):
            key = int(w)
            if key not in word_to_db:
                word_to_db[key] = []
            word_to_db[key].append(d_idx)

        # For each query feature, find all matching db features (same visual word)
        for q_idx, w in enumerate(query_visual_words):
            key = int(w)
            if key in word_to_db:
                for d_idx in word_to_db[key]:
                    corr.append([q_idx, d_idx])

        correspondences.append(corr)

    return correspondences


def ransac_affine(query_geometry, shortlist_geometry, correspondences, inlier_threshold):
    """

    query_geometry: 2D array with geometry of the query
    shortlist_geometry: list of 2D arrays with geometry of top-ranked images
    correspondences: list of lists of correspondences
    inlier_threshold: threshold for inliers of the spatial verification
    return -> 
    inlier_counts: 1D array with number of inliers per image
    transformations: 3D array with the transformation per image
    """

    K = len(shortlist_geometry)
    transformations = np.zeros((K, 3, 3))
    inliers_counts = np.zeros((K, ))

    for k in range(K):
        best_score = 0
        A_best = None

        corr = np.array(correspondences[k])
        N = len(corr)

        if len(corr) == 0:
            continue

        N = len(corr)
        # Pre-compute all centres for vectorised inlier counting
        q_pts = query_geometry[corr[:, 0], :2]          # (N, 2)
        d_pts = shortlist_geometry[k][corr[:, 1], :2]   # (N, 2)
        q_pts_h = np.column_stack([q_pts, np.ones(N)])  # (N, 3)

        for n in range(N):
            q_id = corr[n, 0]
            d_id = corr[n, 1]

            Aq = get_A_matrix_from_geom(query_geometry[q_id])   # shape of local feature from the query
            Ad = get_A_matrix_from_geom(shortlist_geometry[k][d_id])  # shape of local feature from DB image

            ### estimate transformation hypothesis A and the number of inliers - your code
            try:
                if abs(np.linalg.det(Aq)) < 1e-8:
                    continue
                A = Ad @ np.linalg.inv(Aq)  # maps query image coords -> db image coords
            except np.linalg.LinAlgError:
                continue

            # Project all query centres through A and count inliers
            pred = (A @ q_pts_h.T).T[:, :2]   # (N, 2)
            if not np.isfinite(pred).all():
                continue
            dist = np.sqrt(((pred - d_pts) ** 2).sum(axis=1))
            number_of_inliers = int((dist < inlier_threshold).sum())

            if number_of_inliers > best_score:
                best_score = number_of_inliers
                A_best = A

        inliers_counts[k] = best_score
        if A_best is not None:
            transformations[k] = A_best

    return transformations, inliers_counts


def search_spatial_verification(query_visual_words, query_geometry, candidatelist_visual_words, candidatelist_geometries, inlier_threshold):
    """

    query_visual_words: 1D array with visual words of the query 
    query_geometry: 2D array with geometry of the query
    candidatelist_visual_words: list of 1D arrays with visual words of top-ranked images 
    candidatelist_geometry: list of 2D arrays with geometry of top-ranked images
    inlier_threshold: threshold for inliers of the spatial verification
    inlier_counts: 1D array with number of inliers per image
    transformations: 3D array with the transformation per image
    """
    corrs = get_tentative_correspondences(query_visual_words, candidatelist_visual_words)    
    transformations, inliers_counts = ransac_affine(query_geometry, candidatelist_geometries, corrs, inlier_threshold)
    return inliers_counts, transformations



### ========================================================
def main():

    with open('mpv_lab_retrieval_data.pkl', 'rb') as handle:
        p = pickle.load(handle)     

    visual_words = p['visual_words']
    geometries = p['geometries']
    img_names = p['img_names']
    img_names = ['imgs/'+x+'.jpg' for x in img_names]
    print(len(img_names))
    num_visual_words = 50000+1  # for the codebook we used to generate the provided visual words

    # spatial verification parameters
    shortlist_size = 50
    inlier_threshold=8

    t = time.time()
    idf = get_idf(visual_words, num_visual_words)
    db = create_db(visual_words, num_visual_words, idf)
    print("DB created in {:.5}s".format(time.time()-t))

    q_id = 367 # pick a query     
    t = time.time()
    ranked_img_ids, scores = retrieve(db, visual_words[q_id], idf)
    print("query performed in {:.3f}s".format(time.time() - t))
    print(ranked_img_ids[:10], scores[:10])

    bbox_xyxy = [350, 200, 700, 600] # pick a bounding box
    query_visual_words_inbox, query_geometry_inbox = get_query_data(visual_words, geometries, q_id, bbox_xyxy)
    t = time.time()
    ranked_img_ids, scores = retrieve(db, query_visual_words_inbox, idf)
    print("query-cropped performed in {:.3f}s".format(time.time() - t))
    print(ranked_img_ids[:10], scores[:10])

    shortlist_ids = ranked_img_ids[:shortlist_size]  # apply SP only to most similar images
    shortlist_visual_word, shortlist_geometry = get_shortlist_data(visual_words, geometries, shortlist_ids)

    t = time.time()
    scores_sp, transformations = search_spatial_verification(query_visual_words_inbox, query_geometry_inbox, shortlist_visual_word, shortlist_geometry, inlier_threshold)
    print("spatial verification performed in {:.3f}s".format(time.time() - t))

    idxs = np.argsort(-scores_sp)
    scores_sp = scores_sp[idxs]
    transformations = transformations[idxs]
    top_img_ids = ranked_img_ids[idxs]
    print(top_img_ids[:10], scores_sp[:10])

    # will create fig.png - check it out
    vis_results(img_names, q_id, bbox_xyxy, top_img_ids, scores_sp, transformations)



if __name__ == '__main__':
    main()

